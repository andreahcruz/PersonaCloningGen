"""Ownership audit of the frozen blog test. Does not print titles or bodies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
VALIDATION = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
EXECUTION = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
OUT = Path(__file__).resolve().parents[1] / "metrics" / "frozen_test_audit.json"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    digest = hashlib.sha256(TEST.read_bytes()).hexdigest()
    sample = rows(TEST)
    validation = rows(VALIDATION) if VALIDATION.is_file() else []
    executed_groups = set()
    if EXECUTION.is_file():
        for row in rows(EXECUTION):
            for key in ("group_id", "family_id", "source_group_id"):
                if row.get(key):
                    executed_groups.add(row[key])
    test_groups = {row.get("group_id") for row in sample}
    validation_groups = {row.get("group_id") for row in validation}
    generations = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/test_generations.jsonl"
    record = {
        "path": str(TEST),
        "sha256": digest,
        "rows": len(sample),
        "strata": sorted({row.get("stratum") for row in sample}),
        "stratum_counts": {
            name: sum(row.get("stratum") == name for row in sample)
            for name in sorted({row.get("stratum") for row in sample})
        },
        "splits": sorted({row.get("split") for row in sample}),
        "unique_group_ids": len(test_groups),
        "group_overlap_with_executed_visits": len(test_groups & executed_groups),
        "group_overlap_with_validation_sample": len(test_groups & validation_groups),
        "validation_rows": len(validation),
        "test_generations_exist": generations.is_file(),
        "bodies_read": False,
        "titles_printed": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
