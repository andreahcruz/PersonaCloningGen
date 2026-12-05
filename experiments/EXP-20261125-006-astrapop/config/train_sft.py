"""Reference SFT for the adapted ASTRAPOP pathway. Checkpoint 250 is only read."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
EXAMPLES = ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/style_examples.json"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
OUT = Path(r"D:\hf-models\astrapop\EXP-20261125-006")
STEPS = 24
LR = 5e-5
MAX_LENGTH = 768


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_for(paraphrase: str, refs: list[str]) -> str:
    short = [" ".join(ref.split()[:40]) for ref in refs]
    return "".join(f"[REF]{ref}[/REF]" for ref in short) + f"[SRC]{paraphrase}[/SRC]"


def main() -> None:
    calibration = json.loads((EXP / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    if not calibration["passed"]:
        raise SystemExit("refusing to train before a passing reward calibration")
    before = sha256(WEIGHTS)
    if before != EXPECTED:
        raise SystemExit(f"checkpoint changed: {before}")
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][16:80]
    refs = [row["text"] for row in json.loads(EXAMPLES.read_text(encoding="utf-8"))["examples"]]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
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
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    first = {}
    for step in range(STEPS):
        row = rows[step % len(rows)]
        prompt = prompt_for(row["paraphrase"], refs)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        answer_ids = answer_ids[:MAX_LENGTH - len(prompt_ids)]
        ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
        labels = ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step == 0:
            first = {"grad_norm": grad_norm, "weight_delta": float((watched.detach().float().cpu() - start).abs().sum())}
        if step % 8 == 0 or step == STEPS - 1:
            print("step", step, round(losses[-1], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT / "sft_adapter")
    report = {
        **first, "steps": STEPS, "learning_rate": LR, "loss_last": losses[-1], "train_rows": len(rows),
        "checkpoint_unchanged": sha256(WEIGHTS) == EXPECTED,
        "sft_sha256": sha256(OUT / "sft_adapter" / "adapter_model.safetensors"),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    (EXP / "metrics" / "sft.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if not report["checkpoint_unchanged"] or first["grad_norm"] == 0:
        raise SystemExit("SFT did not update a separate adapter")


if __name__ == "__main__":
    main()
