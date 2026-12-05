"""Name-masked next-token LoRA versus an ordinary LoRA on the same chunks.

Liu, Diddee, and Ippolito set person-name labels to -100 and leave the attention
mask unchanged. Appendix C's numeric schedule was not recoverable as text, so
both arms use 12 steps, rank 8, alpha 16, and q_proj/v_proj. The base is the
pinned Llama 3.1 snapshot. LIMA merging is not run: that dataset is not local,
and this base is already instruction-tuned. spaCy is not installed; person spans
are the multi-word capitalized names plus Jason, Lemkin, and SaaStr.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
OUT = Path(r"D:\hf-models\literature\EXP-20261125-012")
NAME = re.compile(r"\b(?:Jason Lemkin|Jason|Lemkin|SaaStr|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chunks(tokenizer) -> list[str]:
    skip = {"blog:1"}
    for path in (DEV, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    skip.add(row["id"])
    lines = {}
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == "blog" and row["id"] not in skip:
            lines[row["source_line"]] = row["id"]
        if len(lines) == 8:
            break
    texts = []
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in lines:
                content = " ".join((json.loads(line).get("content") or "").split())
                ids = tokenizer(content, add_special_tokens=False, truncation=True, max_length=256).input_ids
                texts.append(tokenizer.decode(ids))
    return texts


def load():
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model


def name_positions(tokenizer, text: str) -> set[int]:
    spans = [(match.start(), match.end()) for match in NAME.finditer(text)]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return {
        index for index, (start, end) in enumerate(encoded["offset_mapping"])
        if any(not (end <= left or start >= right) for left, right in spans)
    }


def train(mask_names: bool, tokenizer, texts: list[str], dest: Path) -> dict:
    model = load()
    watched = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    start = watched.detach().float().cpu().clone()
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=2e-4)
    masked = 0
    total = 0
    last = None
    grad = 0.0
    for step in range(12):
        text = texts[step % len(texts)]
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        labels = ids.clone()
        if mask_names:
            positions = name_positions(tokenizer, text)
            for index in positions:
                if index < labels.shape[1]:
                    labels[0, index] = -100
            masked += len(positions)
        total += int(ids.shape[1])
        logits = model(input_ids=ids).logits[:, :-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        last = float(loss.detach())
        print(dest.name, step, round(last, 4), flush=True)
    delta = float((watched.detach().float().cpu() - start).abs().sum())
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest)
    del model
    torch.cuda.empty_cache()
    return {"grad_norm": grad, "weight_delta": delta, "last_loss": last, "masked_token_mentions": masked, "tokens": total, "sha256": sha256(dest / "adapter_model.safetensors")}


def main() -> None:
    if sha256(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise SystemExit("checkpoint 250 changed")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    texts = chunks(tokenizer)
    if len(texts) < 8:
        raise SystemExit("not enough chunks")
    report = {
        "ordinary": train(False, tokenizer, texts, OUT / "ordinary"),
        "name_masked": train(True, tokenizer, texts, OUT / "name_masked"),
        "checkpoint_unchanged": sha256(CHECKPOINT / "adapter_model.safetensors") == EXPECTED,
        "lima_merge": "not run; LIMA is not local and the base is already instruction-tuned",
        "name_detector": "capitalized multi-word spans plus Jason, Lemkin, and SaaStr; spaCy was not installed",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if report["ordinary"]["weight_delta"] == 0 or report["name_masked"]["weight_delta"] == 0:
        raise SystemExit("an adapter did not move")
    if report["name_masked"]["masked_token_mentions"] == 0:
        raise SystemExit("name masking found no tokens")


if __name__ == "__main__":
    main()
