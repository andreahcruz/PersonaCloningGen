"""Build a small train-only RAFT sample. No model is called and no facts are invented.

Each example uses one source sentence as the oracle. The answer quotes that sentence.
Distractors are other train documents that do not contain the entity or the number.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
AUDIT = json.loads((ROOT / "experiments/EXP-20261123-002-editors-style-imitation/metrics/audit_sample.json").read_text(encoding="utf-8"))
EXCLUDED = set(AUDIT["ids"])
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
ENTITY_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?(?:\s*(?:million|billion|ARR))?", re.IGNORECASE)
SKIP_ENTITIES = {"The", "This", "That", "These", "Those", "There", "Here", "And", "But", "So", "If", "When", "What", "Why", "How"}


def main() -> None:
    meta = []
    with SEQUENCES.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "train" or row["id"] in EXCLUDED:
                continue
            meta.append({"id": row["id"], "title": row.get("title"), "source_line": row["source_line"], "authorship": row.get("authorship")})
    needed = {row["source_line"]: row["id"] for row in meta}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    docs = []
    for row in meta:
        text = bodies[row["id"]]
        docs.append({**row, "text": text})
    candidates = []
    for doc in docs:
        for match in SENTENCE_RE.finditer(doc["text"][:4000]):
            sentence = " ".join(match.group().split())
            if not 12 <= len(sentence.split()) <= 45:
                continue
            entities = [item for item in ENTITY_RE.findall(sentence) if item.split()[0] not in SKIP_ENTITIES]
            numbers = NUMBER_RE.findall(sentence)
            if not entities or not numbers:
                continue
            entity = entities[0]
            number = numbers[0]
            if len(number) < 2:
                continue
            candidates.append({"id": doc["id"], "title": doc["title"], "authorship": doc["authorship"], "sentence": sentence, "entity": entity, "number": number})
    unique = []
    for item in candidates:
        entity_hits = [doc["id"] for doc in docs if item["entity"] in doc["text"]]
        number_hits = [doc["id"] for doc in docs if item["number"] in doc["text"]]
        if entity_hits == [item["id"]] and number_hits == [item["id"]]:
            unique.append(item)
        if len(unique) >= 8:
            break
    rng = random.Random(298)
    examples = []
    for item in unique:
        pool = [doc for doc in docs if doc["id"] != item["id"] and item["entity"] not in doc["text"] and item["number"] not in doc["text"]]
        rng.shuffle(pool)
        distractors = []
        for doc in pool:
            snippet = " ".join(doc["text"].split()[:80])
            if item["sentence"] in doc["text"] or item["number"] in snippet:
                continue
            distractors.append({"id": doc["id"], "title": doc["title"], "snippet": snippet})
            if len(distractors) == 4:
                break
        answer = (
            "##begin_quote## " + item["sentence"] + " ##end_quote## "
            "The figure in that quotation is " + item["number"] + "."
        )
        question = f"What figure does the passage give in connection with {item['entity']}?"
        ok = (
            item["number"] in item["sentence"]
            and item["entity"] in item["sentence"]
            and item["sentence"] in answer
            and len(distractors) == 4
            and all(item["number"] not in row["snippet"] and item["entity"] not in row["snippet"] for row in distractors)
        )
        examples.append({
            "question": question,
            "oracle_id": item["id"],
            "oracle_title": item["title"],
            "oracle_sentence": item["sentence"],
            "entity": item["entity"],
            "number": item["number"],
            "answer": answer,
            "distractors": distractors,
            "oracle_present": True,
            "validation_ok": ok,
            "note": "Oracle is one sentence, not the full article. An oracle-absent copy would keep the same answer and drop the oracle sentence.",
        })
    out = EXP / "metrics" / "raft_pilot_sample.json"
    out.write_text(json.dumps({"count": len(examples), "passed": sum(item["validation_ok"] for item in examples), "examples": examples}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("candidates", len(candidates), "unique", len(unique), "passed", sum(item["validation_ok"] for item in examples), flush=True)


if __name__ == "__main__":
    main()
