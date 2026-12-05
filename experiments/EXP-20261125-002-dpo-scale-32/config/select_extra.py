"""Append 20 train articles to the existing 12. Evaluation ids stay out."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/selected.jsonl"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DEV = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"


def excluded() -> set[str]:
    ids = {"blog:1"}
    for path in (DEV, HELD, PRIOR):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
    return ids


def main() -> None:
    if not (EXP / "SCALING_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    blocked = excluded()
    chosen = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "train" or row.get("source") != "blog" or row["id"] in blocked:
            continue
        if "guest post" in (row.get("title") or "").lower():
            continue
        chosen.append(row)
        if len(chosen) == 20:
            break
    needed = {row["source_line"]: row for row in chosen}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[index] = json.loads(line).get("content") or ""
    rows = []
    for row in chosen:
        text = " ".join(bodies[row["source_line"]].split())
        if len(text.split()) < 120:
            continue
        rows.append({"id": row["id"], "title": row["title"], "source_line": row["source_line"], "chosen": text, "chosen_words": len(text.split())})
    out = EXP / "raw" / "selected_extra.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print({"added": len(rows)}, flush=True)


if __name__ == "__main__":
    main()
