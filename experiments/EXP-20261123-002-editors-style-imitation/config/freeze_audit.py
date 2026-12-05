"""Freeze the audit document ids before any neutral statement is generated."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
INDICES = [0, 204, 409, 613, 818, 1022, 1227, 1431]


def main() -> None:
    ids = []
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(json.loads(line)["id"])
    ids = sorted(ids)
    if len(ids) != 1637:
        raise SystemExit(f"expected 1637 train ids, found {len(ids)}")
    chosen = [ids[index] for index in INDICES]
    payload = {
        "rule": "sorted train-sequence ids at fixed indexes, chosen before extraction",
        "indexes": INDICES,
        "ids": chosen,
        "includes_blog_1": "blog:1" in chosen,
    }
    out = EXP / "metrics" / "audit_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing["ids"] != chosen:
            raise SystemExit("audit sample already frozen with different ids")
    else:
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
