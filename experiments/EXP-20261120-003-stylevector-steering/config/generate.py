"""Title-only generation with optional StyleVector addition on new tokens only."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common import ALPHAS, CHECKPOINT, EXPECTED_250, EXP, LAYERS, PINNED

WINDOW = 8192
MAX_NEW = 2008
OUT = EXP / "PAIRED_GENERATIONS.jsonl"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


ACTIVE = {"steer": None}


def candidates() -> list[dict]:
    rows = [{"name": "none", "layer": None, "alpha": 0.0}]
    for layer in LAYERS:
        for alpha in ALPHAS:
            rows.append({"name": f"L{layer}-a{alpha}", "layer": layer, "alpha": alpha})
    return rows


def _causal_forward(model):
    stack = [model]
    seen = set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        fn = getattr(node, "forward", None)
        if getattr(fn, "__name__", "") == "_CausalLM_fast_forward":
            return fn
        for attr in ("base_model", "model"):
            stack.append(getattr(node, attr, None))
    raise RuntimeError("Unsloth cached decode function was not found")


def install_decode_steering(model) -> None:
    """Add the style vector on cached decode, which skips layer forward hooks.

    Unsloth's decode loop does not call decoder-layer forward, so a hook never
    sees generated tokens. This replaces that one closed-over function with the
    same loop plus the layer-output addition from equation 11.
    """
    forward = _causal_forward(model)
    cells = dict(zip(forward.__code__.co_freevars, forward.__closure__))
    inference_cell = cells["fast_forward_inference"]
    original = inference_cell.cell_contents
    if getattr(original, "__name__", "") == "steered_decode":
        return
    inner = dict(zip(original.__code__.co_freevars, original.__closure__))
    attention_fn = inner["attention_fast_forward_inference"].cell_contents
    mlp_fn = inner["mlp_fast_forward_inference"].cell_contents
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
                attention_mask,
                (bsz, q_len),
                X,
                seq_len,
                sliding_window=getattr(self.config, "sliding_window", None),
            )
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                attention_mask = attention_mask.eq(0)
        rotary_seq_len = max(kv_seq_len, int(position_ids.max().item()) + 1)
        next_decoder_cache = []
        steer = ACTIVE["steer"]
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
            X += residual
            if steer is not None and steer.layer == idx:
                vec = steer.vector.to(device=X.device, dtype=X.dtype)
                X = X + steer.alpha * vec.view(1, 1, -1)
                steer.decode_calls += 1
            next_decoder_cache.append(present_key_value)
        X = fast_rms_layernorm_inference(self.model.norm, X, XX=XX, XX2=XX2, variance=variance)
        return BaseModelOutputWithPast(last_hidden_state=X, past_key_values=next_decoder_cache, hidden_states=[], attentions=[])

    inference_cell.cell_contents = steered_decode


class Steering:
    def __init__(self, vector: torch.Tensor, alpha: float, layer: int):
        self.decode_calls = 0
        self.vector = vector
        self.alpha = alpha
        self.layer = layer

    def close(self) -> None:
        ACTIVE["steer"] = None


def complete(model, tokenizer, instruction: str, seed: int, steer: Steering | None) -> dict:
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=MAX_NEW,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    new_tokens = output[0][prompt_tokens:].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {
        "answer": text,
        "prompt_tokens": prompt_tokens,
        "decode_hook_calls": 0 if steer is None else steer.decode_calls,
        **stop_metadata(new_tokens, model.generation_config.eos_token_id, MAX_NEW),
    }


def main() -> None:
    stage = sys.argv[1]
    wanted = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else {"base", "checkpoint250"}
    selected = sys.argv[3] if len(sys.argv) > 3 else None
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_250:
        raise SystemExit("checkpoint 250 hash changed")
    topics = [row for row in read_jsonl(EXP / "FROZEN_EVALUATION_TOPICS.jsonl") if row["stage"] == stage]
    specs = [row for row in candidates() if selected is None or row["name"] in {selected, "none"}]
    done = {(row.get("model"), row.get("candidate"), row.get("prompt_id"), row.get("stage")) for row in read_jsonl(OUT)}
    from unsloth import FastLanguageModel

    for model_name in ("base", "checkpoint250"):
        if model_name not in wanted:
            continue
        path = PINNED if model_name == "base" else CHECKPOINT
        pending = [
            (topic, spec) for topic in topics for spec in specs
            if (model_name, spec["name"], topic["prompt_id"], stage) not in done
        ]
        if not pending:
            print("skip", model_name, flush=True)
            continue
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path),
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        install_decode_steering(model)
        digest = "base" if model_name == "base" else sha256_file(path / "adapter_model.safetensors")
        vectors = {}
        with OUT.open("a", encoding="utf-8") as handle:
            for topic, spec in pending:
                steer = None
                ACTIVE["steer"] = None
                if spec["name"] != "none":
                    if spec["layer"] not in vectors:
                        payload = json.loads((EXP / "metrics" / "directions" / f"{model_name}_layer{spec['layer']}.json").read_text(encoding="utf-8"))
                        vectors[spec["layer"]] = torch.tensor(payload["vector"], dtype=torch.float32)
                    steer = Steering(vectors[spec["layer"]], spec["alpha"], spec["layer"])
                    ACTIVE["steer"] = steer
                started = time.perf_counter()
                generated = complete(model, tokenizer, topic["instruction"], topic["seed"], steer)
                if steer is not None:
                    produced = generated["generated_tokens_including_stop"]
                    if not (produced - 1 <= steer.decode_calls <= produced):
                        raise RuntimeError(f"steering ran {steer.decode_calls} times for {produced} tokens")
                    steer.close()
                record = {
                    "model": model_name,
                    "candidate": spec["name"],
                    "layer": spec["layer"],
                    "alpha": spec["alpha"],
                    "stage": stage,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "group_id": topic["group_id"],
                    "stratum": topic["stratum"],
                    "title": topic["title"],
                    "seed": topic["seed"],
                    "instruction": topic["instruction"],
                    "adapter_sha256": digest,
                    "seconds": round(time.perf_counter() - started, 2),
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(stage, model_name, spec["name"], topic["prompt_id"], record["seconds"], record.get("stop_reason"), record["decode_hook_calls"], flush=True)
        del model, tokenizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
