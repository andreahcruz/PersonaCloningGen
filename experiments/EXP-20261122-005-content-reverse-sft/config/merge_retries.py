"""Add retry instructions that pass the same filter. Does not drop an earlier acceptance."""
from __future__ import annotations

import json
from pathlib import Path

import filter_instructions as filt

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
VISITS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_CONTROL_VISITS.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    bodies = {row["id"]: row for row in read_jsonl(VISITS)}
    accepted = read_jsonl(EXP / "raw" / "accepted_instructions.jsonl")
    have = {row["id"] for row in accepted}
    recovered, still = [], []
    for row in read_jsonl(EXP / "raw" / "content_instructions_retry.jsonl"):
        decision = filt.classify(row["instruction"], bodies[row["id"]]["output"])
        record = {**row, **decision}
        if decision["reject_reasons"] or row["id"] in have:
            still.append(record)
        else:
            recovered.append(record)
            have.add(row["id"])
    combined = accepted + recovered
    (EXP / "raw" / "accepted_instructions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined), encoding="utf-8"
    )
    (EXP / "raw" / "rejected_after_retry.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in still), encoding="utf-8"
    )
    print(json.dumps({"accepted": len(combined), "recovered": len(recovered), "still_rejected": len(still)}))


if __name__ == "__main__":
    main()
