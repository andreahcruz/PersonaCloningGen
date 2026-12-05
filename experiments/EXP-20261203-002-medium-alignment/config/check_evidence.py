"""Deterministic evidence check for the registered development benchmark.

Does not generate text and does not score a new adapter.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
JOINT = Path("experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl")
AMOUNT = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:k|m|b|million|billion)?", re.I)


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def check(text: str, required: list[str], forbidden: list[str]) -> dict:
    folded = norm(text)
    present = [item for item in required if norm(item) in folded]
    blocked = [item for item in forbidden if norm(item) in folded]
    extras = []
    allowed = {norm(item) for item in required}
    for found in AMOUNT.findall(text):
        if norm(found) not in allowed:
            extras.append(" ".join(found.split()))
    return {
        "required_present": present,
        "required_missing": [item for item in required if item not in present],
        "forbidden_present": blocked,
        "amounts_not_in_required_list": extras,
        "passes": bool(present) and not blocked and len(present) == len(required),
    }


def main() -> None:
    targets = {}
    with JOINT.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("kind") == "counterfactual":
                targets[row.get("id")] = row.get("output") or ""
    rows = [json.loads(line) for line in (EXP / "GROUNDED_DEVELOPMENT_BENCHMARK.jsonl").open(encoding="utf-8")]
    reference_pass = 0
    missing_target = 0
    corruption_caught = 0
    omission_caught = 0
    extra_caught = 0
    for row in rows:
        text = targets.get(row["id"])
        if text is None:
            missing_target += 1
            continue
        required = row["required_amounts"]
        forbidden = row["forbidden_amounts"]
        if check(text, required, forbidden)["passes"]:
            reference_pass += 1
        swapped = text.replace(required[0], forbidden[0])
        if check(swapped, required, forbidden)["forbidden_present"]:
            corruption_caught += 1
        omitted = text.replace(required[0], "")
        if check(omitted, required, forbidden)["required_missing"]:
            omission_caught += 1
        invented = text + " The company also reported $999b."
        if "$999b" in " ".join(check(invented, required, forbidden)["amounts_not_in_required_list"]):
            extra_caught += 1
    summary = {
        "benchmark_rows": len(rows),
        "reference_targets_found": len(rows) - missing_target,
        "reference_targets_pass": reference_pass,
        "swapped_forbidden_caught": corruption_caught,
        "omitted_required_caught": omission_caught,
        "invented_amount_flagged": extra_caught,
        "generations_scored": 0,
    }
    (EXP / "metrics/evidence_checker.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
