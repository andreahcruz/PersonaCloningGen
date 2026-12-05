"""One-step DPO gradient smoke tests. Weights are not saved or updated."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
BETA = 0.1
LENGTHS = [896, 2048, 4096, 8192]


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
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    return model


def pack(tokenizer, prompt: str, answer: str, limit: int) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = limit - len(prompt_ids)
    if room < 8:
        raise RuntimeError("prompt leaves no room")
    answer_ids = answer_ids[:room]
    return {
        "input_ids": torch.tensor([prompt_ids + answer_ids]),
        "prompt_len": len(prompt_ids),
        "tokens": len(prompt_ids) + len(answer_ids),
    }


def completion_logprob(model, batch) -> torch.Tensor:
    output = model(input_ids=batch["input_ids"].to(model.device))
    logits = output.logits[:, :-1, :]
    target = batch["input_ids"].to(model.device)[:, 1:]
    token_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(target.shape[1], device=target.device)
    return token_lp[0, positions >= (batch["prompt_len"] - 1)].sum()


def grad_vector(model) -> torch.Tensor:
    pieces = [parameter.grad.detach().float().reshape(-1).cpu() for parameter in model.parameters() if parameter.grad is not None]
    return torch.cat(pieces)


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    row = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][1]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    full = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + len(tokenizer(row["chosen"], add_special_tokens=False)["input_ids"]) + 1
    model = load(tokenizer)
    before = {name: parameter.detach().float().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    results = []
    reference = None
    for limit in LENGTHS:
        chosen = pack(tokenizer, prompt, row["chosen"], limit)
        rejected = pack(tokenizer, prompt, row["rejected"], limit)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.no_grad():
                chosen_ref = float(completion_logprob(model, chosen))
                rejected_ref = float(completion_logprob(model, rejected))
            model.zero_grad(set_to_none=True)
            chosen_lp = completion_logprob(model, chosen)
            rejected_lp = completion_logprob(model, rejected)
            margin = BETA * ((chosen_lp - chosen_ref) - (rejected_lp - rejected_ref))
            loss = -F.logsigmoid(margin)
            loss.backward()
            joint = grad_vector(model)
            joint_finite = bool(torch.isfinite(joint).all())
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                margin0 = BETA * ((float(chosen_lp.detach()) - chosen_ref) - (float(rejected_lp.detach()) - rejected_ref))
                weight_chosen = -torch.sigmoid(torch.tensor(-margin0)) * BETA
                weight_rejected = torch.sigmoid(torch.tensor(-margin0)) * BETA
            (weight_chosen * completion_logprob(model, chosen)).backward()
            (weight_rejected * completion_logprob(model, rejected)).backward()
            split = grad_vector(model)
            difference = float((joint - split).abs().max()) if joint.shape == split.shape else None
            if limit == 896:
                reference = joint
            same_as_short = None if reference is None or limit == 896 else float((joint[: reference.numel()] - reference).abs().max()) if False else None
            record = {
                "limit": limit,
                "pair_id": row["id"],
                "full_chosen_sequence": full,
                "chosen_tokens": chosen["tokens"],
                "rejected_tokens": rejected["tokens"],
                "loss": float(loss.detach()),
                "joint_finite": joint_finite,
                "split_finite": bool(torch.isfinite(split).all()),
                "joint_split_max_abs": difference,
                "grad_l1": float(joint.abs().sum()),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                "seconds": round(time.perf_counter() - started, 2),
                "weights_unchanged": all(torch.equal(parameter.detach().float().cpu(), before[name]) for name, parameter in model.named_parameters() if name in before),
                "status": "ok",
            }
            del joint, split, chosen_lp, rejected_lp, loss
        except torch.cuda.OutOfMemoryError as exc:
            record = {"limit": limit, "status": "oom", "error": str(exc).splitlines()[0][:240]}
            torch.cuda.empty_cache()
        results.append(record)
        print(record["limit"], record["status"], record.get("peak_allocated_mib"), record.get("joint_split_max_abs"), flush=True)
        model.zero_grad(set_to_none=True)
        if record["status"] != "ok":
            break
    changed = 0.0
    for name, parameter in model.named_parameters():
        if name in before:
            changed = max(changed, float((parameter.detach().float().cpu() - before[name]).abs().max()))
    payload = {"pair_id": row["id"], "full_chosen_sequence": full, "max_weight_abs_change": changed, "runs": results}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "memory_smoke.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    print("smoke_done", changed, flush=True)


if __name__ == "__main__":
    main()
