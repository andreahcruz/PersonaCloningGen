"""Hardware capacity probe. Actual decoding, no quality panel and no training.

EOS is suppressed only inside the output-ceiling stress so the length is exercised.
Those rows are diagnostics. They are not quality drafts.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    ADAPTER,
    BASE,
    BLOG_INSTRUCTION,
    EOS_IDS,
    EXP,
    EXPECTED_ADAPTER,
    PAD_ID,
    REVISION,
    dir_hash,
)

INPUT_LENGTHS = [2048, 4096, 6144, 8192]
OUTPUT_CEILINGS = [4096, 6144, 8192]
DECODE_PROBE_TOKENS = 64
CHUNK = 256
MEMORY_STOP_MIB = 15500


class BanEos(LogitsProcessor):
    def __init__(self, eos_ids: list[int]) -> None:
        self.eos_ids = eos_ids

    def __call__(self, input_ids, scores):
        for eos_id in self.eos_ids:
            if 0 <= eos_id < scores.shape[-1]:
                scores[:, eos_id] = torch.finfo(scores.dtype).min
        return scores


def nvidia() -> dict:
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")]
    return {
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def memory() -> dict:
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        "num_alloc_retries": int(stats.get("num_alloc_retries", 0)),
        "num_ooms": int(stats.get("num_ooms", 0)),
        **nvidia(),
    }


def too_hot(row: dict) -> bool:
    return row.get("shared_mib", 0) > 0 or row.get("nvidia_used_mib", 0) >= MEMORY_STOP_MIB or row.get("peak_allocated_mib", 0) >= 15800


def supports_logits_to_keep(model) -> bool:
    candidate = model
    for _ in range(4):
        checker = getattr(candidate, "_supports_logits_to_keep", None)
        if checker is not None:
            return bool(checker())
        candidate = getattr(candidate, "base_model", None) or getattr(getattr(candidate, "model", None), "model", None)
        if candidate is None:
            return False
    return False


def generation_defaults(model, tokenizer) -> dict:
    config = model.generation_config
    names = [
        "max_length", "max_new_tokens", "do_sample", "temperature", "top_p", "top_k",
        "min_p", "typical_p", "repetition_penalty", "num_beams", "min_length", "min_new_tokens",
        "eos_token_id", "pad_token_id", "bos_token_id", "use_cache", "output_logits",
        "output_scores", "output_attentions", "output_hidden_states", "return_dict_in_generate",
        "renormalize_logits", "cache_implementation",
    ]
    values = {}
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        values[name] = value
    return {
        "generation_config": values,
        "model_max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
        "tokenizer_model_max_length_before_override": None,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "supports_logits_to_keep": supports_logits_to_keep(model),
        "generate_sets_logits_to_keep": True,
        "sdp": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }


def chat_ids(tokenizer, content: str) -> list[int]:
    """Match the closeout path: render text, then call the tokenizer again."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    direct = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
    )
    if torch.is_tensor(direct):
        direct_ids = direct.view(-1).tolist()
    elif isinstance(direct, dict) or hasattr(direct, "input_ids"):
        ids_obj = direct["input_ids"]
        direct_ids = ids_obj.view(-1).tolist() if torch.is_tensor(ids_obj) else list(ids_obj[0] if isinstance(ids_obj[0], list) else ids_obj)
    else:
        direct_ids = [int(token) for token in direct]
    ids = encoded["input_ids"][0].tolist()
    return ids, prompt, direct_ids


def exact_length(tokenizer, target: int) -> list[int]:
    content = "Write a blog post in the style of Jason Lemkin about: capacity probe"
    ids, _, _ = chat_ids(tokenizer, content)
    filler = tokenizer.encode(" growth", add_special_tokens=False)
    header = "<|start_header_id|>assistant<|end_header_id|>"
    prompt = tokenizer.decode(ids, skip_special_tokens=False)
    if header not in prompt:
        raise SystemExit("assistant header missing from the capacity prompt")
    # Insert filler tokens immediately before the assistant header.
    header_ids = tokenizer(header, add_special_tokens=False)["input_ids"]
    # The rendered prompt already contains the header. Find it from the tail.
    tail = ids[-len(header_ids):]
    # Header tokenization can differ from the embedded header. Search the token span.
    span = None
    for width in range(4, 16):
        piece = tokenizer.decode(ids[-width:], skip_special_tokens=False)
        if "assistant" in piece and piece.rstrip().endswith("|>"):
            span = width
            break
    if span is None:
        raise SystemExit("could not locate the assistant header span")
    body = ids[:-span]
    suffix = ids[-span:]
    while len(body) + len(suffix) < target:
        body.extend(filler)
    body = body[: target - len(suffix)]
    built = body + suffix
    if len(built) != target:
        raise SystemExit(f"built {len(built)} tokens, wanted {target}")
    return built


def forward_prefill(model, ids: list[int], logits_to_keep: int | None) -> dict:
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    kwargs = {"input_ids": input_ids, "attention_mask": attention, "use_cache": True}
    if logits_to_keep is not None:
        kwargs["logits_to_keep"] = logits_to_keep
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model(**kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    logits = output.logits
    cache_device = None
    past = getattr(output, "past_key_values", None)
    try:
        layer = past.layers[0]
        key = getattr(layer, "keys", None)
        if key is None:
            key = getattr(layer, "key_cache", None)
        if key is not None:
            cache_device = str(key.device)
    except (AttributeError, IndexError, TypeError):
        cache_device = type(past).__name__ if past is not None else None
    row = {
        "seconds": round(elapsed, 3),
        "logit_shape": list(logits.shape),
        "cache_device": cache_device,
        **memory(),
    }
    del output, logits, input_ids, attention
    torch.cuda.empty_cache()
    return row


def sampled_decode(model, tokenizer, ids: list[int], new_tokens: int) -> dict:
    set_seed(29863)
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=PAD_ID,
            eos_token_id=EOS_IDS,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    produced = int(output.shape[1] - input_ids.shape[1])
    row = {
        "generated_tokens": produced,
        "seconds": round(elapsed, 3),
        "tokens_per_second_including_prefill": round(produced / elapsed, 3) if elapsed else None,
        "last_token_id": int(output[0, -1].item()) if produced else None,
        "stop_reason": "eos" if produced and int(output[0, -1].item()) in set(EOS_IDS) else "length",
        **memory(),
    }
    del output
    torch.cuda.empty_cache()
    return row


def stress_output(model, ids: list[int], ceiling: int) -> dict:
    """Decode in chunks with EOS banned. Stop before a shared-memory spill."""
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    produced = 0
    started = time.perf_counter()
    reason = "ceiling"
    snapshots = []
    torch.cuda.reset_peak_memory_stats()
    try:
        while produced < ceiling:
            step = min(CHUNK, ceiling - produced)
            torch.cuda.synchronize()
            with torch.inference_mode():
                output = model.generate(
                    input_ids,
                    attention_mask=attention,
                    max_new_tokens=step,
                    do_sample=False,
                    pad_token_id=PAD_ID,
                    eos_token_id=EOS_IDS,
                    logits_processor=LogitsProcessorList([BanEos(EOS_IDS)]),
                )
            torch.cuda.synchronize()
            new_count = int(output.shape[1] - input_ids.shape[1])
            produced += new_count
            input_ids = output
            attention = torch.ones_like(input_ids)
            snap = {"generated_tokens": produced, **memory()}
            snapshots.append(snap)
            del output
            if new_count < step:
                reason = "early_stop"
                break
            if too_hot(snap):
                reason = "memory_guard"
                break
    except RuntimeError as exc:
        reason = "failed"
        snapshots.append({"error": str(exc)[:500], **memory()})
    elapsed = time.perf_counter() - started
    torch.cuda.empty_cache()
    return {
        "ceiling": ceiling,
        "generated_tokens": produced,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(produced / elapsed, 3) if elapsed and produced else None,
        "stop_reason": reason,
        "eos_suppressed": True,
        "snapshots": snapshots,
        **memory(),
    }


def backend_probe(model, ids: list[int]) -> list[dict]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rows = []
    options = {
        "default": None,
        "flash": SDPBackend.FLASH_ATTENTION,
        "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
        "math": SDPBackend.MATH,
    }
    probe = ids[:512]
    for name, backend in options.items():
        try:
            if backend is None:
                row = forward_prefill(model, probe, 1)
            else:
                with sdpa_kernel(backend):
                    row = forward_prefill(model, probe, 1)
            row["backend"] = name
            row["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            row = {"backend": name, "status": "failed", "error": str(exc)[:400]}
        rows.append(row)
        print(f"backend {name} {row.get('status')} {row.get('seconds')}", flush=True)
    return rows


def greedy_divergence(model, tokenizer, left_ids: list[int], right_ids: list[int]) -> dict:
    def run(ids: list[int]) -> list[int]:
        input_ids = torch.tensor([ids], device=model.device)
        attention = torch.ones_like(input_ids)
        with torch.inference_mode():
            output = model.generate(
                input_ids, attention_mask=attention, max_new_tokens=32, do_sample=False,
                pad_token_id=PAD_ID, eos_token_id=EOS_IDS,
            )
        return output[0, input_ids.shape[1]:].tolist()
    left = run(left_ids)
    right = run(right_ids)
    return {"match": left == right, "left_tokens": len(left), "right_tokens": len(right), "left_head": left[:8], "right_head": right[:8]}


def main() -> None:
    if dir_hash(ADAPTER) != EXPECTED_ADAPTER:
        raise SystemExit("adapter hash mismatch")
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
    metrics = EXP / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    before = nvidia()
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    tokenizer.model_max_length = 10**9
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    load_seconds = round(time.perf_counter() - load_started, 3)
    defaults = generation_defaults(model, tokenizer)
    short = BLOG_INSTRUCTION.format(title="capacity probe")
    closeout_ids, prompt, direct_ids = chat_ids(tokenizer, short)
    special = {
        "closeout_path_tokens": len(closeout_ids),
        "direct_template_tokens": len(direct_ids),
        "closeout_prefix": closeout_ids[:8],
        "direct_prefix": direct_ids[:8],
        "prefixes_match": closeout_ids == direct_ids,
        "bos_id": tokenizer.bos_token_id,
        "closeout_bos_count": closeout_ids.count(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None,
        "direct_bos_count": direct_ids.count(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else None,
        "prompt_tail": prompt[-120:],
    }
    divergence = greedy_divergence(model, tokenizer, closeout_ids, direct_ids) if closeout_ids != direct_ids else {"match": True, "reason": "token_ids_identical"}
    logit_compare = {}
    base_ids = exact_length(tokenizer, 2048)
    logit_compare["full"] = forward_prefill(model, base_ids, None)
    logit_compare["last_position"] = forward_prefill(model, base_ids, 1)
    backends = backend_probe(model, base_ids)
    ladder = []
    stop = False
    for length in INPUT_LENGTHS:
        if stop:
            break
        ids = exact_length(tokenizer, length)
        row = {"input_tokens": length, "phase": "input_ladder"}
        try:
            prefill = forward_prefill(model, ids, 1)
            decoded = sampled_decode(model, tokenizer, ids, DECODE_PROBE_TOKENS)
            prefill_seconds = prefill["seconds"]
            decode_seconds = max(0.0, decoded["seconds"] - prefill_seconds)
            row.update({
                "status": "ok",
                "prefill": prefill,
                "decode": decoded,
                "prefill_seconds": prefill_seconds,
                "approximate_decode_seconds": round(decode_seconds, 3),
                "approximate_decode_tokens_per_second": round(decoded["generated_tokens"] / decode_seconds, 3) if decode_seconds else None,
            })
            if too_hot(decoded) or too_hot(prefill) or prefill_seconds > 60:
                row["usable"] = False
                stop = True
            else:
                row["usable"] = True
        except RuntimeError as exc:
            row.update({"status": "failed", "error": str(exc)[:500], "usable": False})
            stop = True
        ladder.append(row)
        print(f"input {length} {row.get('status')} usable={row.get('usable')} prefill={row.get('prefill_seconds')}", flush=True)
        torch.cuda.empty_cache()
    short_ids, _, _ = chat_ids(tokenizer, short)
    ceilings = []
    for ceiling in OUTPUT_CEILINGS:
        row = stress_output(model, short_ids, ceiling)
        row["usable"] = row["stop_reason"] == "ceiling" and not too_hot(row)
        ceilings.append(row)
        print(f"output {ceiling} {row['stop_reason']} tokens={row['generated_tokens']}", flush=True)
        if row["stop_reason"] in {"failed", "memory_guard"} or too_hot(row):
            break
        torch.cuda.empty_cache()
    usable_inputs = [row["input_tokens"] for row in ladder if row.get("usable")]
    usable_outputs = [row["ceiling"] for row in ceilings if row.get("usable")]
    # Leave headroom for a blog-sized completion. Do not treat the largest
    # successful prefill as the prompt budget.
    largest_input = max(usable_inputs) if usable_inputs else None
    largest_output = max(usable_outputs) if usable_outputs else None
    decision = {
        "largest_usable_prefill_tokens": largest_input,
        "largest_usable_forced_output_tokens": largest_output,
        "operational_note": "Prompt budget plus the per-medium output ceiling must stay inside the usable region with margin. Hardware capacity is not the optimal context amount.",
        "special_token_path": "closeout double-tokenization stays the control because it is the historical call",
        "special_tokens_identical": special["prefixes_match"],
        "greedy_paths_match": divergence.get("match"),
        "logits_to_keep_supported": defaults["supports_logits_to_keep"],
    }
    report = {
        "before_load": before,
        "load_seconds": load_seconds,
        "after_load": memory(),
        "defaults": defaults,
        "special_tokens": special,
        "path_divergence": divergence,
        "logit_compare_2048": logit_compare,
        "attention_backends_512": backends,
        "input_ladder": ladder,
        "output_stress": ceilings,
        "decision": decision,
        "adapter_hash": EXPECTED_ADAPTER,
        "unsloth_imported": "unsloth" in sys.modules,
    }
    (metrics / "capacity.json").write_text(json.dumps(report), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
