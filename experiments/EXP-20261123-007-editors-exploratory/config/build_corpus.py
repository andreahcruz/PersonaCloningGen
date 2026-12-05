"""Build an imperfect neutral-statement corpus. Evaluation articles are excluded."""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+")
RHETORIC_RE = re.compile(r"\b(?:I|me|my|we|our|folks|gonna|wanna)\b|!", re.IGNORECASE)
SYSTEM = (
    "Rewrite the sentence as one plain sentence. Remove first person, slang, and exclamation. "
    "Keep the main claim. Output one line only."
)


def excluded_ids() -> set[str]:
    ids = set()
    for path in (DEV, HELD):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
    return ids


def ollama(sentence: str) -> str:
    body = json.dumps({
        "model": "qwen2.5:14b",
        "system": SYSTEM,
        "prompt": sentence,
        "stream": False,
        "options": {"temperature": 0, "seed": 298, "num_predict": 80},
    }).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8")).get("response", "").strip().splitlines()[0].strip()


def main() -> None:
    blocked = excluded_ids()
    chosen = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "train" or row["id"] in blocked:
            continue
        chosen.append({"id": row["id"], "source_line": row["source_line"], "title": row.get("title")})
    chosen = chosen[::40][:32]
    needed = {row["source_line"]: row["id"] for row in chosen}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    rows = []
    seen = set()
    noise = 0
    for doc in chosen:
        passage = " ".join(bodies[doc["id"]].split()[:400])
        taken = 0
        for match in SENTENCE_RE.finditer(passage):
            sentence = " ".join(match.group().split())
            if not 8 <= len(sentence.split()) <= 40:
                continue
            try:
                statement = ollama(sentence)
            except Exception as exc:
                print("skip", doc["id"], exc, flush=True)
                continue
            key = statement.lower()
            if len(statement.split()) < 6 or key in seen or statement == sentence:
                continue
            seen.add(key)
            if RHETORIC_RE.search(statement):
                noise += 1
            rows.append({
                "id": doc["id"],
                "title": doc["title"],
                "source_sentence": sentence,
                "statement": statement,
                "style_text": " ".join(bodies[doc["id"]].split()[:180]),
            })
            taken += 1
            print(doc["id"], taken, statement[:90], flush=True)
            if taken == 4:
                break
    out = EXP / "raw" / "neutral_statements.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {"documents": len(chosen), "statements": len(rows), "residual_rhetoric": noise, "excluded_eval_ids": len(blocked)}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "corpus.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
