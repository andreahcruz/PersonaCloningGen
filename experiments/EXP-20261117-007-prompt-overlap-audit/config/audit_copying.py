"""Locate the eight-word training matches in the development drafts. Does not generate."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
GENERATIONS = ROOT / "experiments/EXP-20261117-006-all-blog-sft/raw/blog_generations.jsonl"
TRAIN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"


def grams(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z']+", text.lower())
    return [" ".join(words[index:index + 8]) for index in range(max(0, len(words) - 7))]


def main() -> None:
    rows = [json.loads(line) for line in GENERATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = {}
    for row in rows:
        if row["arm"] == "instruct":
            continue
        for gram in set(grams(row["answer"])):
            wanted.setdefault(gram, []).append(row["arm"] + "|" + row["id"])
    hits = defaultdict(list)
    for line in TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found = set(grams(row["output"])) & set(wanted)
        for gram in found:
            hits[gram].append({"source": row["source_document_id"], "task": row["task"]})
    report = []
    for gram, owners in sorted(hits.items()):
        sources = sorted({item["source"] for item in owners})
        report.append({
            "gram": gram,
            "drafts": sorted(set(wanted[gram])),
            "training_sources": sources,
            "training_visits": len(owners),
            "social_format": bool(re.search(r"\bt co\b|jasonlk|pic twitter", gram)),
        })
    (EXP / "metrics/copied_8grams.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
