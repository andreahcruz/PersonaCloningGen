"""Train-only oracle sentences with two distractors. The rejected RAFT sample is not reused."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
NUMBER_RE = re.compile(r"\b\d[\d,]*\b")


def blocked() -> set[str]:
    ids = {"blog:1"}
    for path in (DEV, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
    return ids


def main() -> None:
    skip = blocked()
    docs = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") == "train" and row.get("source") == "blog" and row["id"] not in skip:
            docs.append(row)
    needed = {row["source_line"]: row for row in docs[::8][:180]}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[index] = json.loads(line).get("content") or ""
    sentences = []
    for row in needed.values():
        passage = " ".join(bodies[row["source_line"]].split()[:400])
        for match in SENTENCE_RE.finditer(passage):
            sentence = " ".join(match.group().split())
            numbers = NUMBER_RE.findall(sentence)
            if 8 <= len(sentence.split()) <= 40 and numbers and "http" not in sentence.lower() and "www" not in sentence.lower():
                sentences.append({"id": row["id"], "sentence": sentence, "number": numbers[0]})
                break
    examples = []
    for index, row in enumerate(sentences):
        distractors = [other["sentence"] for other in sentences if row["number"] not in other["sentence"]]
        if len(distractors) < 2:
            continue
        chosen = distractors[index % len(distractors)], distractors[(index + 7) % len(distractors)]
        if chosen[0] == chosen[1]:
            continue
        documents = [chosen[0], row["sentence"], chosen[1]]
        order = list(range(3))
        random.Random(298 + index).shuffle(order)
        ordered = [documents[item] for item in order]
        oracle_slot = order.index(1) + 1
        prompt = "Documents:\n" + "\n".join(f"[{slot}] {text}" for slot, text in enumerate(ordered, start=1))
        prompt += f"\n\nQuestion: What does the source say that includes {row['number']}?\nAnswer:"
        examples.append({
            "id": row["id"], "number": row["number"], "oracle": row["sentence"],
            "oracle_slot": oracle_slot, "prompt": prompt,             "split": "train",
        })
        if len(examples) == 40:
            break
    for row in examples[32:]:
        row["split"] = "eval"
    out = EXP / "raw" / "examples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples), encoding="utf-8")
    print({"examples": len(examples), "train": sum(row["split"] == "train" for row in examples)}, flush=True)


if __name__ == "__main__":
    main()
