"""Bounded RAFT-style SFT. The answer is the oracle sentence. Checkpoint 250 is only read."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
WEIGHTS = CHECKPOINT / "adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
OUT = Path(r"D:\hf-models\raft\EXP-20261125-005")
STEPS = 30
LR = 5e-6
MAX_LENGTH = 512
MAX_NEW = 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(trainable: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT if not trainable else OUT / "init", is_trainable=trainable)
    model.config.use_cache = not trainable
    if trainable:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def generate(model, tokenizer, rows: list[dict], arm: str) -> list[dict]:
    records = []
    for row in rows:
        encoded = tokenizer(row["prompt"], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**encoded, max_new_tokens=MAX_NEW, do_sample=False)
        text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        records.append({
            "arm": arm, "id": row["id"], "number": row["number"], "output": text,
            "contains_number": row["number"] in text,
        })
        print(arm, row["id"], records[-1]["contains_number"], flush=True)
    return records


def main() -> None:
    before = sha256(WEIGHTS)
    if before != EXPECTED:
        raise SystemExit(f"checkpoint changed before training: {before}")
    rows = [json.loads(line) for line in (EXP / "raw" / "examples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [row for row in rows if row["split"] == "train"]
    eval_rows = [row for row in rows if row["split"] == "eval"]
    if len(train_rows) < 16 or len(eval_rows) < 4:
        raise SystemExit(f"unexpected split sizes {len(train_rows)} {len(eval_rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    frozen = load(False)
    frozen.eval()
    baseline = generate(frozen, tokenizer, eval_rows, "checkpoint250")
    del frozen
    torch.cuda.empty_cache()
    starter = load(False)
    starter.save_pretrained(OUT / "init")
    del starter
    torch.cuda.empty_cache()
    model = load(True)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=LR)
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for step in range(STEPS):
        row = train_rows[step % len(train_rows)]
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["oracle"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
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
            delta = float((watched.detach().float().cpu() - start).abs().sum())
            first = {"grad_norm": grad_norm, "weight_delta": delta}
        if step % 10 == 0 or step == STEPS - 1:
            print("step", step, round(losses[-1], 4), flush=True)
    model.save_pretrained(OUT / "raft_adapter")
    trained_hash = sha256(OUT / "raft_adapter" / "adapter_model.safetensors")
    after = sha256(WEIGHTS)
    model.config.use_cache = True
    model.eval()
    trained = generate(model, tokenizer, eval_rows, "raft")
    report = {
        **first, "steps": STEPS, "learning_rate": LR, "loss_last": losses[-1],
        "train_examples": len(train_rows), "eval_examples": len(eval_rows),
        "checkpoint_unchanged": after == EXPECTED, "trained_sha256": trained_hash,
        "baseline_number_rate": sum(row["contains_number"] for row in baseline) / len(baseline),
        "raft_number_rate": sum(row["contains_number"] for row in trained) / len(trained),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "adaptation": "oracle sentence is the supervised answer; two other train sentences are distractors; not a published RAFT dataset",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (EXP / "raw" / "generations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in baseline + trained), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if after != EXPECTED or first["grad_norm"] == 0 or first["weight_delta"] == 0:
        raise SystemExit("RAFT pilot did not update a separate adapter")


if __name__ == "__main__":
    main()
