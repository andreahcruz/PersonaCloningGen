"""Retrieval arms for a blog-domain Panza comparison. No new training.

No-retrieval drafts are the existing EXP-20261122-005 generations. This script
adds the same eight titles with two train-only BM25 notes. Development,
confirmation, and final-test ids are excluded from retrieval, as is each
prompt's own source id.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
CONTENT = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/adapter/content/checkpoint-104"
TITLE = ROOT / "experiments/EXP-20261122-005-content-reverse-sft/adapter/title/checkpoint-104"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
EXPECTED = {
    "checkpoint250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "content": "ab26f778dc3134166856b8937d75901ca1f2c0939af9feaf4801405212406978",
    "title": "0ed10bb6692a03b10d7afc0a22786ad92467fbc3c5c542d5d3c36fb17fe5ac03",
}
PATHS = {"checkpoint250": CHECKPOINT, "content": CONTENT, "title": TITLE}
WORD = re.compile(r"[a-z']+")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def blocked() -> set[str]:
    ids = {"blog:1"}
    for path in (TOPICS, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
    return ids


def index_docs(skip: set[str]) -> list[dict]:
    chosen = {}
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == "blog" and row["id"] not in skip:
            chosen[row["source_line"]] = row["id"]
    docs = []
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in chosen:
                content = " ".join((json.loads(line).get("content") or "").split()[:160])
                docs.append({"id": chosen[index], "text": content, "tokens": tokens(content)})
    return docs


def bm25(query: str, docs: list[dict]) -> list[dict]:
    df = Counter()
    for row in docs:
        df.update(set(row["tokens"]))
    n = len(docs)
    avg = sum(len(row["tokens"]) for row in docs) / n
    idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}
    scored = []
    for row in docs:
        counts = Counter(row["tokens"])
        score = 0.0
        for term in tokens(query):
            freq = counts.get(term)
            if not freq:
                continue
            score += idf.get(term, 0) * (freq * 1.5) / (freq + 1.5 * (1 - 0.75 + 0.75 * len(row["tokens"]) / avg))
        scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:2]]


def main() -> None:
    for name, path in PATHS.items():
        if sha256(path / "adapter_model.safetensors") != EXPECTED[name]:
            raise SystemExit(name)
    topics = [json.loads(line) for line in TOPICS.read_text(encoding="utf-8").splitlines() if line.strip()]
    topics = [row for row in topics if row.get("stage") == "development" and row.get("condition") == "p0"][:8]
    docs = index_docs(blocked())
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT, adapter_name="checkpoint250")
    model.load_adapter(CONTENT, adapter_name="content")
    model.load_adapter(TITLE, adapter_name="title")
    model.eval()
    rows = []
    for name in ("checkpoint250", "content", "title"):
        model.set_adapter(name)
        for topic in topics:
            notes = bm25(topic["title"], [row for row in docs if row["id"] != topic["id"]])
            instruction = topic["instruction"] + "\n\nRelevant notes:\n" + "\n".join(f"[{index}] {row['text']}" for index, row in enumerate(notes, start=1))
            torch.manual_seed(int(topic["seed"]))
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=2008, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            note_words = set().union(*(set(row["tokens"]) for row in notes))
            overlap = len(set(tokens(text)) & note_words) / max(1, len(note_words))
            rows.append({"arm": name + "_retrieval", "id": topic["id"], "title": topic["title"], "seed": topic["seed"], "output": text, "words": len(text.split()), "note_ids": [row["id"] for row in notes], "note_overlap": round(overlap, 3)})
            print(rows[-1]["arm"], topic["id"], rows[-1]["words"], rows[-1]["note_overlap"], flush=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "generations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    if sha256(CHECKPOINT / "adapter_model.safetensors") != EXPECTED["checkpoint250"]:
        raise SystemExit("checkpoint changed")


if __name__ == "__main__":
    main()
