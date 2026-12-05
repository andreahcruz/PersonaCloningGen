"""Four-title inference comparison for the existing RAFT adapter. No retraining."""
from __future__ import annotations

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
RAFT = Path(r"D:\hf-models\raft\EXP-20261125-005\raft_adapter")
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
MAX_NEW = 2008
WORD = re.compile(r"[a-z']+")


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
    chosen = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == "blog" and row["id"] not in skip:
            chosen.append(row)
    needed = {row["source_line"]: row for row in chosen}
    docs = []
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                content = " ".join((json.loads(line).get("content") or "").split()[:160])
                docs.append({"id": needed[index]["id"], "text": content, "tokens": tokens(content)})
    return docs


def bm25(query: str, docs: list[dict]) -> list[dict]:
    df = Counter()
    for row in docs:
        df.update(set(row["tokens"]))
    n = len(docs)
    avg = sum(len(row["tokens"]) for row in docs) / n
    idf = {term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}
    q = tokens(query)
    scored = []
    for row in docs:
        counts = Counter(row["tokens"])
        score = 0.0
        for term in q:
            if term not in counts:
                continue
            freq = counts[term]
            score += idf.get(term, 0) * (freq * 1.5) / (freq + 1.5 * (1 - 0.75 + 0.75 * len(row["tokens"]) / avg))
        scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:2]]


def load(adapter: Path):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return model


def generate(model, tokenizer, topics: list[dict], evidence: dict[str, list[dict]], arm: str, use_evidence: bool) -> list[dict]:
    rows = []
    for topic in topics:
        torch.manual_seed(int(topic["seed"]))
        instruction = f"Write a blog post in the style of Jason Lemkin about: {topic['title']}"
        if use_evidence:
            notes = "\n".join(f"[{index}] {row['text']}" for index, row in enumerate(evidence[topic["id"]], start=1))
            instruction += "\n\nRelevant notes:\n" + notes
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
                repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        note_words = set()
        if use_evidence:
            note_words = set().union(*(set(row["tokens"]) for row in evidence[topic["id"]]))
        output_words = set(tokens(text))
        rows.append({
            "arm": arm, "id": topic["id"], "title": topic["title"], "stratum": topic["stratum"],
            "seed": topic["seed"], "output": text, "words": len(text.split()),
            "evidence_ids": [row["id"] for row in evidence[topic["id"]]],
            "evidence_word_overlap": round(len(output_words & note_words) / max(1, len(note_words)), 3) if use_evidence else None,
        })
        print(arm, topic["id"], rows[-1]["words"], rows[-1]["evidence_word_overlap"], flush=True)
    return rows


def main() -> None:
    if not (EXP / "EVAL_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    topics = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "development" and row.get("condition") == "p0":
            topics.append(row)
    topics = topics[:4]
    docs = index_docs(blocked())
    evidence = {topic["id"]: bm25(topic["title"], [row for row in docs if row["id"] != topic["id"]]) for topic in topics}
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw" / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    generations = []
    for arm, adapter, use_evidence in (
        ("checkpoint250", CHECKPOINT, False),
        ("checkpoint250_evidence", CHECKPOINT, True),
        ("raft_evidence", RAFT, True),
    ):
        model = load(adapter)
        generations.extend(generate(model, tokenizer, topics, evidence, arm, use_evidence))
        del model
        torch.cuda.empty_cache()
    (EXP / "raw" / "generations.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8")
    print({"drafts": len(generations)}, flush=True)


if __name__ == "__main__":
    main()
