"""DPO on critic-ranked rewrites. The frozen reference is the SFT adapter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
SFT = Path(r"D:\hf-models\astrapop\EXP-20261125-006\sft_adapter")
OUT = Path(r"D:\hf-models\astrapop\EXP-20261125-006\dpo_adapter")
BETA = 0.5
LR = 2e-6
STEPS = 16
MAX_LENGTH = 768


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(adapter: Path, trainable: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    model.config.use_cache = not trainable
    if trainable:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def pack(tokenizer, prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    answer_ids = answer_ids[:MAX_LENGTH - len(prompt_ids)]
    return {"input_ids": torch.tensor([prompt_ids + answer_ids]), "prompt_len": len(prompt_ids)}


def completion_logprob(model, batch) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"].to(model.device)).logits[:, :-1, :]
    target = batch["input_ids"].to(model.device)[:, 1:]
    token_lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    mask = torch.arange(target.shape[1], device=target.device) >= (batch["prompt_len"] - 1)
    return token_lp[0, mask].sum()


def main() -> None:
    if sha256(WEIGHTS) != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    rows = [json.loads(line) for line in (EXP / "raw" / "preferences.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 8:
        raise SystemExit(f"too few critic-ranked pairs: {len(rows)}")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    packed = [(pack(tokenizer, row["prompt"], row["chosen"]), pack(tokenizer, row["prompt"], row["rejected"])) for row in rows]
    reference = load(SFT, False)
    reference.eval()
    cached = []
    with torch.inference_mode():
        for chosen, rejected in packed:
            cached.append((float(completion_logprob(reference, chosen)), float(completion_logprob(reference, rejected))))
    del reference
    torch.cuda.empty_cache()
    model = load(SFT, True)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    first = {}
    for step in range(STEPS):
        chosen, rejected = packed[step % len(packed)]
        ref_chosen, ref_rejected = cached[step % len(packed)]
        policy_chosen = completion_logprob(model, chosen)
        policy_rejected = completion_logprob(model, rejected)
        loss = -F.logsigmoid(BETA * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)))
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step == 0:
            first = {"grad_norm": grad_norm, "weight_delta": float((watched.detach().float().cpu() - start).abs().sum())}
        print("step", step, round(losses[-1], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    report = {
        **first, "steps": STEPS, "beta": BETA, "learning_rate": LR, "pairs": len(rows), "loss_last": losses[-1],
        "checkpoint_unchanged": sha256(WEIGHTS) == EXPECTED,
        "dpo_sha256": sha256(OUT / "adapter_model.safetensors"),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    (EXP / "metrics" / "dpo.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if first["grad_norm"] == 0 or not report["checkpoint_unchanged"]:
        raise SystemExit("DPO did not update a separate adapter")


if __name__ == "__main__":
    main()
