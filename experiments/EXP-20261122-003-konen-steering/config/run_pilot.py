"""Bounded Konen activation-vector pilot.

Paper Eq. 5 and the official last-token code, not the StyleVector direction.
Positive class: 64 train-owned Lemkin openings.
Negative class: the 21 style-agnostic answers already stored by EXP-20261120-003.
Injection adds lambda times the contrast to the MLP output at layers 18, 19, and 20.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments/EXP-20261122-001-rags-style-pilot/raw/style_index.json"
NEUTRAL = ROOT / "experiments/EXP-20261120-003-stylevector-steering/raw/neutral.jsonl"
PANEL = ROOT / "experiments/EXP-20261121-007-length-coherence/FROZEN_DIAGNOSTIC_PANEL.jsonl"
PRIOR = ROOT / "experiments/EXP-20261121-007-length-coherence/MATCHED_GENERATIONS.jsonl"
OUT = EXP / "GENERATIONS.jsonl"
LAYERS = (18, 19, 20)
LAMBDA = 1.0
POSITIVE_N = 64


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def done() -> set[tuple]:
    if not OUT.is_file():
        return set()
    return {(json.loads(line)["arm"], json.loads(line)["panel_index"]) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}


def last_token_states(model, tokenizer, texts: list[str]) -> dict[int, list]:
    import torch

    captured = {layer: [] for layer in LAYERS}

    def make(layer: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer].append(hidden[0, -1].detach().float().cpu())
        return hook

    node = model
    seen = set()
    stack = None
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if hasattr(node, "layers"):
            stack = node.layers
            break
        node = getattr(node, "model", None) or getattr(node, "base_model", None)
    if stack is None:
        raise RuntimeError(f"no decoder layers on {type(model)}")
    handles = [stack[layer].register_forward_hook(make(layer)) for layer in LAYERS]
    try:
        for text in texts:
            encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                model(**encoded)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def contrast(model, tokenizer) -> dict[int, "object"]:
    import torch

    index = json.loads(INDEX.read_text(encoding="utf-8"))
    positive = [row["opening"] for row in index["records"][:POSITIVE_N]]
    negative = [row["neutral"] for row in read_jsonl(NEUTRAL) if row.get("neutral")]
    if len(negative) < 12:
        raise RuntimeError(f"need the stored neutral answers, found {len(negative)}")
    pos = last_token_states(model, tokenizer, positive)
    neg = last_token_states(model, tokenizer, negative)
    vectors = {}
    report = []
    for layer in LAYERS:
        vectors[layer] = torch.stack(pos[layer]).mean(0) - torch.stack(neg[layer]).mean(0)
        report.append({"layer": layer, "positive": len(pos[layer]), "negative": len(neg[layer]), "norm": float(vectors[layer].norm())})
    # Layer-module index, matching model.layers[18:21]. The official script also
    # reads hidden_states[18:21], which is one residual earlier under Hugging Face.
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "vector_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("vectors", report, flush=True)
    return vectors


def install(model, vectors, lam: float):
    import torch
    from unsloth.models.llama import (
        DEVICE_COUNT,
        DEVICE_TYPE_TORCH,
        BaseModelOutputWithPast,
        _prepare_4d_causal_attention_mask_for_sdpa,
        fast_rms_layernorm_inference,
        move_to_device,
    )
    from unsloth_zoo.hf_utils import dtype_from_config
    from unsloth_zoo.utils import _get_dtype

    stack = [model]
    seen = set()
    forward = None
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        candidate = getattr(node, "forward", None)
        if getattr(candidate, "__name__", "") == "_CausalLM_fast_forward":
            forward = candidate
            break
        for attr in ("base_model", "model"):
            stack.append(getattr(node, attr, None))
    if forward is None or "fast_forward_inference" not in forward.__code__.co_freevars:
        raise RuntimeError("Unsloth cached decode function was not found")
    cells = dict(zip(forward.__code__.co_freevars, forward.__closure__))
    inference_cell = cells["fast_forward_inference"]
    original = inference_cell.cell_contents
    inner = dict(zip(original.__code__.co_freevars, original.__closure__))
    attention_fn = inner["attention_fast_forward_inference"].cell_contents
    mlp_fn = inner["mlp_fast_forward_inference"].cell_contents
    calls = {"decode": 0}

    def steered_decode(self, input_ids, past_key_values, position_ids, attention_mask=None, **kwargs):
        input_ids = input_ids[:, : self.max_seq_length]
        bsz, q_len = input_ids.shape
        hd = self.config.hidden_size
        mlp_size = self.config.intermediate_size
        X = self.model.embed_tokens(input_ids)
        X = X.to(_get_dtype(dtype_from_config(self.config)))
        bsz, q_len, hd = X.shape
        assert q_len == 1
        residual = torch.empty((bsz, q_len, hd), dtype=torch.float32, device=f"{DEVICE_TYPE_TORCH}:0")
        _XX = torch.empty((2, bsz, q_len, hd), dtype=torch.float32, device=f"{DEVICE_TYPE_TORCH}:0")
        XX, XX2 = _XX[0], _XX[1]
        variance = torch.empty((bsz, q_len, 1), dtype=torch.float32, device=f"{DEVICE_TYPE_TORCH}:0")
        temp_mlp = torch.empty((2, bsz, 1, mlp_size), dtype=X.dtype, device=f"{DEVICE_TYPE_TORCH}:0")
        temp_gates, temp_ups = (
            tuple(temp_mlp[0].to(torch.device(x)) for x in range(DEVICE_COUNT)),
            tuple(temp_mlp[1].to(torch.device(x)) for x in range(DEVICE_COUNT)),
        )
        seq_len = past_key_values[0][0].shape[-2]
        kv_seq_len = seq_len + 1
        if attention_mask is not None:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask, (bsz, q_len), X, seq_len, sliding_window=getattr(self.config, "sliding_window", None)
            )
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                attention_mask = attention_mask.eq(0)
        rotary_seq_len = max(kv_seq_len, int(position_ids.max().item()) + 1)
        next_decoder_cache = []
        for idx, decoder_layer in enumerate(self.model.layers):
            device_index = getattr(decoder_layer, "_per_layer_device_index", 0)
            X, residual, position_ids = move_to_device(device_index, X, residual, position_ids)
            residual.copy_(X)
            X = fast_rms_layernorm_inference(decoder_layer.input_layernorm, X, XX=XX, XX2=XX2, variance=variance)
            X, present_key_value = attention_fn(
                decoder_layer.self_attn,
                hidden_states=X,
                past_key_value=past_key_values[idx],
                position_ids=position_ids,
                attention_mask=attention_mask,
                do_prefill=not hasattr(decoder_layer.self_attn, "paged_attention"),
                rotary_seq_len=rotary_seq_len,
            )
            X += residual
            residual.copy_(X)
            X = fast_rms_layernorm_inference(decoder_layer.post_attention_layernorm, X, XX=XX, XX2=XX2, variance=variance)
            X = mlp_fn(decoder_layer.mlp, X, temp_gate=temp_gates[device_index], temp_up=temp_ups[device_index])
            if lam and idx in vectors:
                vec = vectors[idx].to(device=X.device, dtype=X.dtype)
                X = X + lam * vec.view(1, 1, -1)
                calls["decode"] += 1
            X += residual
            next_decoder_cache.append(present_key_value)
        X = fast_rms_layernorm_inference(self.model.norm, X, XX=XX, XX2=XX2, variance=variance)
        return BaseModelOutputWithPast(last_hidden_state=X, past_key_values=next_decoder_cache, hidden_states=[], attentions=[])

    inference_cell.cell_contents = steered_decode
    return inference_cell, original, calls


def greedy(model, tokenizer, instruction: str, n: int) -> list[int]:
    import torch

    prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=n,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return output[0][encoded["input_ids"].shape[1]:].tolist()


def sample(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.checkpoint250_pipeline import WINDOW
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + 2008 > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=2008,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][prompt_tokens:].tolist()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, 2008)
    return {
        "answer": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "generated_token_ids": generated,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        **stopping,
    }


def copy_controls() -> None:
    have = done()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        for row in read_jsonl(PRIOR):
            if row["seed"] != 260:
                continue
            key = (f"{row['arm']}_none", row["panel_index"])
            if key in have:
                continue
            record = {
                "arm": f"{row['arm']}_none",
                "panel_index": row["panel_index"],
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "seed": 260,
                "lambda": 0.0,
                "answer": row["answer"],
                "generated_token_ids": row["generated_token_ids"],
                "stop_reason": row["stop_reason"],
                "generated_tokens_including_stop": row["generated_tokens_including_stop"],
                "copied_from": "EXP-20261121-007 seed 260",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    copy_controls()
    panel = read_jsonl(PANEL)
    pending = []
    have = done()
    for arm in ("base", "checkpoint_250"):
        for row in panel:
            if (f"{arm}_konen", row["panel_index"]) not in have:
                pending.append((arm, row))
    print("pending", len(pending), flush=True)
    if not pending:
        return
    from host_finetune.checkpoint250_pipeline import load_adapter
    current = None
    model = tokenizer = None
    try:
        with OUT.open("a", encoding="utf-8") as handle:
            for arm, row in pending:
                if arm != current:
                    if model is not None:
                        del model
                        gc.collect()
                        import torch
                        torch.cuda.empty_cache()
                    if arm == "base":
                        import importlib.util
                        spec = importlib.util.spec_from_file_location(
                            "panel_gen",
                            ROOT / "experiments/EXP-20261121-007-length-coherence/config/generate_panel.py",
                        )
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        model, tokenizer = module.load_base()
                    else:
                        model, tokenizer = load_adapter()
                    vectors = contrast(model, tokenizer)
                    cell, original, calls = install(model, vectors, 0.0)
                    probe = "Write a blog post in the style of Jason Lemkin about: renewal clauses"
                    zero = greedy(model, tokenizer, probe, 8)
                    cell.cell_contents = original
                    plain = greedy(model, tokenizer, probe, 8)
                    install(model, vectors, LAMBDA)
                    match = zero == plain
                    print("alpha_zero_match", arm, match, "zero", zero, "plain", plain, flush=True)
                    if not match:
                        raise RuntimeError(f"lambda 0 did not match the unsteered decode on {arm}")
                    (EXP / "metrics" / f"alpha_zero_{arm}.json").write_text(
                        json.dumps({"match": match, "zero": zero, "plain": plain, "decode_calls_during_zero": calls["decode"]}),
                        encoding="utf-8",
                    )
                    current = arm
                generated = sample(model, tokenizer, row["prompt"], 260)
                record = {
                    "arm": f"{arm}_konen",
                    "panel_index": row["panel_index"],
                    "source_id": row["id"],
                    "group_id": row["group_id"],
                    "stratum": row["stratum"],
                    "title": row["title"],
                    "seed": 260,
                    "lambda": LAMBDA,
                    "layers": list(LAYERS),
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, row["panel_index"], generated["stop_reason"], generated["generated_tokens_including_stop"], flush=True)
    finally:
        if model is not None:
            del model
            gc.collect()


if __name__ == "__main__":
    main()
