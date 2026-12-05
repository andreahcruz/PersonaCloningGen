"""Freeze 12 validation-owned titles before any diagnostic generation.

Rule, fixed before generation: admitted train-ledger blogs with split
validation, sorted by id, first 6 titles that start with 'dear saastr' and
first 6 that do not. The frozen test file is not read.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
SEEDS = [260, 261]


def main() -> None:
    rows = []
    for line in LEDGER.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        title = row.get("title") or ""
        rows.append(
            {
                "id": row["id"],
                "group_id": row.get("group_id"),
                "title": title,
                "stratum": "dear_saastr" if title.lower().startswith("dear saastr") else "conventional",
                "split": "validation",
                "disposition": "admitted",
            }
        )
    rows.sort(key=lambda item: item["id"])
    chosen = []
    for stratum in ("dear_saastr", "conventional"):
        pool = [row for row in rows if row["stratum"] == stratum]
        if len(pool) < 6:
            raise SystemExit(f"fewer than 6 {stratum} validation titles")
        chosen.extend(pool[:6])
    chosen.sort(key=lambda item: (item["stratum"], item["id"]))
    out_rows = []
    for index, row in enumerate(chosen, start=1):
        out_rows.append(
            {
                **row,
                "panel_index": index,
                "prompt": f"Write a blog post in the style of Jason Lemkin about: {row['title']}",
                "seeds": SEEDS,
                "max_new_tokens": 2008,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.15,
                "retrieval": "off",
                "persona": False,
                "format_spec": False,
            }
        )
    path = EXP / "FROZEN_DIAGNOSTIC_PANEL.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out_rows), encoding="utf-8")
    print({stratum: sum(row["stratum"] == stratum for row in out_rows) for stratum in ("dear_saastr", "conventional")})
    print("wrote", len(out_rows))


if __name__ == "__main__":
    main()
