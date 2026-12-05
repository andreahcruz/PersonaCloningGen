"""Automatic PEGASUS paraphrases of train-only sentences. The strict audit file is not reused."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import PegasusForConditionalGeneration, PegasusTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
STYLE = ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/style_examples.json"
MODEL_ID = "tuner007/pegasus_paraphrase"
REVISION = "0159e2949ca73657a2f1329898f51b7bb53b9ab2"
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
TARGET = 128


def blocked() -> set[str]:
    ids = {"blog:1"}
    for path in (DEV, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
    examples = json.loads(STYLE.read_text(encoding="utf-8"))
    for row in examples.get("examples", []):
        if row.get("id"):
            ids.add(row["id"])
    return ids


def main() -> None:
    skip = blocked()
    chosen = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "train" or row.get("source") != "blog" or row["id"] in skip:
            continue
        chosen.append(row)
    chosen = chosen[:: max(1, len(chosen) // TARGET)][:TARGET]
    needed = {row["source_line"]: row for row in chosen}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[index] = json.loads(line).get("content") or ""
    sentences = []
    for row in chosen:
        passage = " ".join(bodies[row["source_line"]].split()[:500])
        for match in SENTENCE_RE.finditer(passage):
            sentence = " ".join(match.group().split())
            if 8 <= len(sentence.split()) <= 40:
                sentences.append({**row, "sentence": sentence})
                break
    tokenizer = PegasusTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model = PegasusForConditionalGeneration.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model.to("cuda").eval()
    out = EXP / "raw" / "pairs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    kept, seen = [], set()
    with out.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(sentences):
            torch.manual_seed(298 + index)
            encoded = tokenizer(row["sentence"], truncation=True, max_length=60, return_tensors="pt")
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=True, top_p=0.80, temperature=1.5, num_beams=8, max_new_tokens=60)
            paraphrase = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            words = paraphrase.split()
            key = paraphrase.lower()
            if len(words) < 4 or key in seen or paraphrase == row["sentence"]:
                print("drop", row["id"], flush=True)
                continue
            seen.add(key)
            record = {
                "id": row["id"], "title": row.get("title"), "target": row["sentence"], "paraphrase": paraphrase,
                "target_words": len(row["sentence"].split()), "paraphrase_words": len(words),
            }
            kept.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(len(kept), row["id"], len(words), flush=True)
    print({"kept": len(kept), "attempted": len(sentences)}, flush=True)


if __name__ == "__main__":
    main()
