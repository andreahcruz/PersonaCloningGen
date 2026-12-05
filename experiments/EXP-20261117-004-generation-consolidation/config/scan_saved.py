"""Read the saved production-budget drafts. Does not generate."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "EXP-20261117-001-production-inference" / "raw" / "budget_pilot.jsonl"
OUT = Path(__file__).resolve().parents[1] / "metrics" / "saved_scan.json"
HASHTAG = re.compile(r"(?:^|\s)#\w+")
CTA = re.compile(r"\b(follow me|join me|link in|more here|check out|subscribe)\b", re.I)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)


def main() -> None:
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    keep = []
    for row in rows:
        preset = row["preset"]
        medium = row["medium"]
        if preset == "corpus_p90" and medium in {"blog", "linkedin"}:
            keep.append(row)
        elif preset == "october" and medium == "x":
            keep.append(row)
    summary = {}
    for row in keep:
        key = f"{row['preset']}:{row['medium']}"
        bucket = summary.setdefault(key, Counter())
        text = row.get("answer") or ""
        bucket["n"] += 1
        bucket["hashtag"] += int(bool(HASHTAG.search(text)))
        bucket["cta"] += int(bool(CTA.search(text)))
        bucket["url"] += int(bool(URL.search(text)))
        bucket["eos"] += int(row.get("stop_reason") == "eos")
        bucket["length"] += int(row.get("stop_reason") == "length")
    payload = {key: dict(value) for key, value in summary.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"n_saved": len(rows), "production_cells": payload}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
