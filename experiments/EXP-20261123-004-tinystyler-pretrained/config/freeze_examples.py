"""Freeze train-only style examples before TinyStyler inference."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
OUT = EXP / "metrics" / "style_examples.json"
INDEXES = [100, 300, 500, 700, 900]
WORD_CAP = 80


def main() -> None:
    rows = []
    with SEQUENCES.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rows = sorted(rows, key=lambda row: row["id"])
    chosen = [rows[index] for index in INDEXES]
    needed = {row["source_line"]: row for row in chosen}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[index] = json.loads(line)["content"]
    examples = []
    for row in chosen:
        text = " ".join(bodies[row["source_line"]].split()[:WORD_CAP])
        examples.append({
            "id": row["id"],
            "title": row.get("title"),
            "split": row.get("split"),
            "source_line": row["source_line"],
            "word_cap": WORD_CAP,
            "text": text,
        })
    payload = {
        "rule": "sorted train ids at fixed indexes; first 80 words; chosen before inference",
        "indexes": INDEXES,
        "examples": examples,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.is_file():
        existing = json.loads(OUT.read_text(encoding="utf-8"))
        if [item["id"] for item in existing["examples"]] != [item["id"] for item in examples]:
            raise SystemExit("style examples already exist with different ids")
        print("style examples unchanged")
        return
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print([item["id"] for item in examples])


if __name__ == "__main__":
    main()
