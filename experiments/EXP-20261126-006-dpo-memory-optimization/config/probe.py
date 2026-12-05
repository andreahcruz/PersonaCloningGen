"""Chunked DPO log probabilities. Disposable weights only. Tolerances are fixed before the run."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path

os.environ["UNSLOTH_IS_PRESENT"] = "1"

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from unsloth_zoo.fused_losses.cross_entropy_loss import (
    compute_fused_ce_loss,
    unsloth_fused_ce_loss,
)

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
BETA = 0.1
TARGET_GB = 1.5
CHUNK_TOKENS = 1024
LOGPROB_ATOL = 5e-3
LOSS_ATOL = 1e-4
GRAD_ATOL = 1e-3


def use_cudnn_attention() -> None:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(True)


def enable_checkpoint(model) -> None:
    causal = model.base_model.model
    causal.train()
    causal.model.train()
    causal.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    layer = causal.model.layers[0]
    if not (layer.training and layer.gradient_checkpointing):
        raise RuntimeError("gradient checkpointing is inactive")


def load(tokenizer):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT, is_trainable=True)
    model.config.use_cache = False
    model.train()
    enable_checkpoint(model)
    return model


def pack(tokenizer, prompt: str, answer: str, limit: int) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = limit - len(prompt_ids)
    if room < 8:
        raise RuntimeError("prompt leaves no room")
    kept = answer_ids[:room]
    return {
        "input_ids": torch.tensor([prompt_ids + kept]),
        "prompt_len": len(prompt_ids),
        "tokens": len(prompt_ids) + len(kept),
        "truncated": len(answer_ids) > len(kept),
        "ends_with_eot": kept[-1] == tokenizer.eos_token_id,
    }


def eager_logprob(model, batch) -> torch.Tensor:
    enable_checkpoint(model)
    output = model(input_ids=batch["input_ids"].to(model.device))
    logits = output.logits[:, :-1, :]
    target = batch["input_ids"].to(model.device)[:, 1:]
    token_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(target.shape[1], device=target.device)
    return token_lp[0, positions >= (batch["prompt_len"] - 1)].sum()


def backbone_and_head(model):
    causal = model.base_model.model
    causal.gradient_checkpointing_enable()
    return causal.model, causal.lm_head


def chunked_logprob(model, batch) -> torch.Tensor:
    enable_checkpoint(model)
    decoder, head = backbone_and_head(model)
    hidden = decoder(input_ids=batch["input_ids"].to(model.device), use_cache=False).last_hidden_state
    labels = batch["input_ids"].to(hidden.device).clone()
    labels[:, : batch["prompt_len"]] = -100
    n_items = torch.ones((), device=hidden.device, dtype=torch.float32)
    n_chunks = max(1, (hidden.shape[1] + CHUNK_TOKENS - 1) // CHUNK_TOKENS)
    if hidden.requires_grad:
        loss = unsloth_fused_ce_loss(
            None, hidden, head.weight, None, labels,
            n_items=n_items, target_gb=TARGET_GB, torch_compile=False, n_chunks=n_chunks,
        )
        return -loss
    shifted = hidden[:, :-1, :]
    targets = labels[:, 1:]
    flat_hidden = shifted.reshape(-1, shifted.shape[-1])
    flat_targets = targets.reshape(-1)
    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for hidden_piece, target_piece in zip(flat_hidden.split(CHUNK_TOKENS), flat_targets.split(CHUNK_TOKENS)):
        piece, _ = compute_fused_ce_loss(
            hidden_piece, head.weight, None, target_piece,
            n_items=n_items, shift_labels=False,
        )
        total = total + piece
    return -total


def grads(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }


def dpo_backward(model, chosen, rejected, chosen_ref, rejected_ref, logprob) -> dict:
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        policy_chosen = float(logprob(model, chosen).detach())
        policy_rejected = float(logprob(model, rejected).detach())
    margin = BETA * ((policy_chosen - chosen_ref) - (policy_rejected - rejected_ref))
    weight_chosen = -torch.sigmoid(torch.tensor(-margin, device=model.device)) * BETA
    weight_rejected = torch.sigmoid(torch.tensor(-margin, device=model.device)) * BETA
    (weight_chosen * logprob(model, chosen)).backward()
    (weight_rejected * logprob(model, rejected)).backward()
    loss = float(-F.logsigmoid(torch.tensor(margin)))
    found = grads(model)
    return {
        "loss": loss,
        "margin": margin,
        "chosen": policy_chosen,
        "rejected": policy_rejected,
        "grads": found,
        "grad_norm": float(torch.nn.utils.clip_grad_norm_(list(found.values()), 1e9)) if False else None,
    }


def grad_norm(found: dict[str, torch.Tensor]) -> float:
    return float(torch.sqrt(sum(tensor.square().sum() for tensor in found.values())))


def max_abs(left: dict, right: dict) -> float:
    names = sorted(set(left) | set(right))
    return max(float((left[name] - right[name]).abs().max()) for name in names)


def gradient_alignment(left: dict, right: dict) -> dict:
    names = sorted(set(left) | set(right))
    worst_name = max(names, key=lambda name: float((left[name] - right[name]).abs().max()))
    left_flat = torch.cat([left[name].reshape(-1) for name in names])
    right_flat = torch.cat([right[name].reshape(-1) for name in names])
    left_norm = torch.linalg.vector_norm(left_flat)
    right_norm = torch.linalg.vector_norm(right_flat)
    dot = torch.dot(left_flat, right_flat)
    cosine = float(dot / (left_norm * right_norm))
    return {
        "left_norm": float(left_norm),
        "right_norm": float(right_norm),
        "dot": float(dot),
        "cosine": cosine,
        "worst_parameter": worst_name,
        "worst_eager_abs": float(left[worst_name].abs().max()),
        "worst_abs": float((left[worst_name] - right[worst_name]).abs().max()),
    }


def memory() -> dict:
    torch.cuda.synchronize()
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used, total = [float(part) for part in text.split(",")]
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
    }


def main() -> None:
    use_cudnn_attention()
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("full unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    long_row = rows[1]
    short_row = rows[0]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": long_row["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    short_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": short_row["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    model = load(tokenizer)
    decoder_name, head_name = type(backbone_and_head(model)[0]).__name__, type(backbone_and_head(model)[1]).__name__
    report = {
        "tolerances": {"logprob_atol": LOGPROB_ATOL, "loss_atol": LOSS_ATOL, "grad_atol": GRAD_ATOL},
        "decoder": decoder_name,
        "lm_head": head_name,
        "attention": getattr(model.config, "_attn_implementation", None),
        "target_gb": TARGET_GB,
        "checks": [],
        "benchmarks": [],
    }
    cases = {
        "truncated_long": (
            pack(tokenizer, prompt, long_row["chosen"], 896),
            pack(tokenizer, prompt, long_row["rejected"], 896),
        ),
        "short_complete": (
            pack(tokenizer, short_prompt, short_row["chosen"], 896),
            pack(tokenizer, short_prompt, short_row["rejected"], 896),
        ),
    }
    references = {}
    with torch.no_grad():
        for name, (chosen, rejected) in cases.items():
            references[name] = (float(eager_logprob(model, chosen)), float(eager_logprob(model, rejected)))
    for name, (chosen, rejected) in cases.items():
        eager = dpo_backward(model, chosen, rejected, *references[name], eager_logprob)
        chunked = dpo_backward(model, chosen, rejected, *references[name], chunked_logprob)
        difference = max_abs(eager["grads"], chunked["grads"])
        report["checks"].append({
            "case": name,
            "margin": "zero",
            "chosen_tokens": chosen["tokens"],
            "rejected_tokens": rejected["tokens"],
            "truncated": chosen["truncated"],
            "eot_supervised": chosen["ends_with_eot"],
            "eager_chosen": eager["chosen"],
            "chunked_chosen": chunked["chosen"],
            "eager_rejected": eager["rejected"],
            "chunked_rejected": chunked["rejected"],
            "chosen_abs": abs(eager["chosen"] - chunked["chosen"]),
            "rejected_abs": abs(eager["rejected"] - chunked["rejected"]),
            "loss_abs": abs(eager["loss"] - chunked["loss"]),
            "grad_max_abs": difference,
            "eager_grad_norm": grad_norm(eager["grads"]),
            "chunked_grad_norm": grad_norm(chunked["grads"]),
            "trainable": len(eager["grads"]),
            "alignment": gradient_alignment(eager["grads"], chunked["grads"]),
            "logprob_pass": (
                abs(eager["chosen"] - chunked["chosen"]) <= LOGPROB_ATOL
                and abs(eager["rejected"] - chunked["rejected"]) <= LOGPROB_ATOL
                and abs(eager["loss"] - chunked["loss"]) <= LOSS_ATOL
            ),
            "grad_abs_pass": difference <= GRAD_ATOL,
            "pass": False,
        })
        item = report["checks"][-1]
        item["pass"] = item["logprob_pass"] and item["grad_abs_pass"]
        print("check", name, item["logprob_pass"], item["grad_abs_pass"], round(difference, 6), round(item["alignment"]["cosine"], 8), item["alignment"]["worst_parameter"], flush=True)
    model.zero_grad(set_to_none=True)
    for logprob, label in ((eager_logprob, "eager"), (chunked_logprob, "chunked")):
        total = None
        for name, (chosen, rejected) in cases.items():
            piece = dpo_backward(model, chosen, rejected, *references[name], logprob)
            if total is None:
                total = piece["grads"]
            else:
                total = {key: total[key] + piece["grads"][key] for key in total}
        if label == "eager":
            eager_accum = total
        else:
            chunked_accum = total
    accum_diff = max_abs(eager_accum, chunked_accum)
    report["accumulation"] = {"grad_max_abs": accum_diff, "pass": accum_diff <= GRAD_ATOL}
    print("accumulation", report["accumulation"], flush=True)
    logprobs_match = all(item["logprob_pass"] for item in report["checks"])
    directions_match = all(item["alignment"]["cosine"] >= 0.999 for item in report["checks"])
    if not logprobs_match or not directions_match:
        report["status"] = "equivalence_failed"
        (EXP / "metrics").mkdir(parents=True, exist_ok=True)
        (EXP / "metrics" / "optimization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("chunked path missed the predeclared log-probability tolerance or gradient direction")
    chosen, rejected = cases["truncated_long"]
    model.zero_grad(set_to_none=True)
    before = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=5e-6)
    chunked = dpo_backward(model, chosen, rejected, *references["truncated_long"], chunked_logprob)
    torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
    optimizer.step()
    changed = max(float((parameter.detach().float().cpu() - before[name]).abs().max()) for name, parameter in model.named_parameters() if name in before)
    with torch.no_grad():
        moved_chosen = float(chunked_logprob(model, chosen))
    eager_after = dpo_backward(model, chosen, rejected, *references["truncated_long"], eager_logprob)
    chunked_after = dpo_backward(model, chosen, rejected, *references["truncated_long"], chunked_logprob)
    after_diff = max_abs(eager_after["grads"], chunked_after["grads"])
    report["optimizer_step"] = {
        "max_weight_abs_change": changed,
        "chosen_logprob_after": moved_chosen,
        "margin_after": chunked_after["margin"],
        "grad_max_abs_after_step": after_diff,
        "pass": changed > 0 and after_diff <= GRAD_ATOL and abs(eager_after["chosen"] - chunked_after["chosen"]) <= LOGPROB_ATOL,
    }
    print("optimizer", report["optimizer_step"], flush=True)
    model.zero_grad(set_to_none=True)
    lengths = [896, 2048, 4096, 5137, 8192]
    for limit in lengths:
        chosen = pack(tokenizer, prompt, long_row["chosen"], limit)
        rejected = pack(tokenizer, prompt, long_row["rejected"], limit)
        if limit > 5137 and chosen["tokens"] <= 5137:
            report["benchmarks"].append({"limit": limit, "status": "no_real_pair_of_this_length", "chosen_tokens": chosen["tokens"]})
            print("skip", limit, flush=True)
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.no_grad():
                ref_started = time.perf_counter()
                chosen_ref = float(chunked_logprob(model, chosen))
                rejected_ref = float(chunked_logprob(model, rejected))
                ref_seconds = time.perf_counter() - ref_started
            step_started = time.perf_counter()
            result = dpo_backward(model, chosen, rejected, chosen_ref, rejected_ref, chunked_logprob)
            finite = all(torch.isfinite(tensor).all() for tensor in result["grads"].values())
            torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
            optimizer.step()
            record = {
                "limit": limit,
                "kind": "real_pair",
                "chosen_tokens": chosen["tokens"],
                "rejected_tokens": rejected["tokens"],
                "reference_seconds": round(ref_seconds, 2),
                "backward_seconds": round(time.perf_counter() - step_started, 2),
                "total_seconds": round(time.perf_counter() - started, 2),
                "loss": result["loss"],
                "grad_finite": finite,
                "grad_norm": grad_norm(result["grads"]),
                **memory(),
                "status": "ok",
            }
        except torch.cuda.OutOfMemoryError as exc:
            record = {"limit": limit, "status": "oom", "error": str(exc).splitlines()[0][:200]}
            torch.cuda.empty_cache()
        report["benchmarks"].append(record)
        (EXP / "metrics").mkdir(parents=True, exist_ok=True)
        (EXP / "metrics" / "optimization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("bench", record.get("limit"), record.get("status"), record.get("peak_allocated_mib"), record.get("nvidia_used_mib"), record.get("total_seconds"), flush=True)
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        if record.get("status") != "ok" or record.get("nvidia_used_mib", 0) >= 15800 or record.get("total_seconds", 0) > 120:
            break
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "optimization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    print("optimization_done", flush=True)


if __name__ == "__main__":
    main()
