"""Freeze the TinyStyler audit ids before any paraphrase is generated."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
OUT = EXP / "metrics" / "audit_sample.json"
INDEXES = [50, 250, 450, 650, 850, 1050, 1250, 1450]


def main() -> None:
    ids = []
    with SEQUENCES.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.append(json.loads(line)["id"])
    ids = sorted(ids)
    if max(INDEXES) >= len(ids):
        raise SystemExit(f"train set has {len(ids)} ids")
    chosen = [ids[index] for index in INDEXES]
    payload = {
        "rule": "sorted train-sequence ids at fixed indexes, chosen before paraphrasing",
        "indexes": INDEXES,
        "ids": chosen,
        "n_train_ids": len(ids),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.is_file():
        existing = json.loads(OUT.read_text(encoding="utf-8"))
        if existing.get("ids") != chosen:
            raise SystemExit("audit sample already exists with different ids")
        print("audit sample unchanged", chosen)
        return
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
