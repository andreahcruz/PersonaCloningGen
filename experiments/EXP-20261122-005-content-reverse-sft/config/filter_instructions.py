"""Keep reverse instructions that do not invent numbers or copy the article.

Automated filter. Not a human review. Rejected rows are preserved.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
VISITS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_CONTROL_VISITS.jsonl"
MADE = EXP / "raw" / "content_instructions.jsonl"
NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?\b")
LENGTH_CUE = re.compile(r"\b\d[\d,]*-?\s*words?\b", re.I)


def grams(text: str) -> set[str]:
    tokens = text.split()
    return {" ".join(tokens[index:index + 8]) for index in range(max(0, len(tokens) - 7))}


def classify(instruction: str, body: str) -> dict:
    cleaned = LENGTH_CUE.sub("", instruction)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,")
    invented = sorted(set(NUMBER.findall(cleaned)) - set(NUMBER.findall(body)))
    shared = len(grams(cleaned) & grams(body))
    reasons = []
    if invented:
        reasons.append("invented_number")
    if shared > 20:
        reasons.append("copied_8gram")
    if len(cleaned.split()) < 12:
        reasons.append("too_short")
    return {"instruction": cleaned, "invented_numbers": invented, "shared_8grams": shared, "reject_reasons": reasons}


def main() -> None:
    bodies = {json.loads(line)["id"]: json.loads(line) for line in VISITS.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [json.loads(line) for line in MADE.read_text(encoding="utf-8").splitlines() if line.strip()]
    accepted, rejected = [], []
    for row in rows:
        source = bodies[row["id"]]
        decision = classify(row["instruction"], source["output"])
        record = {**row, **decision}
        reasons = decision["reject_reasons"]
        if reasons:
            record["reject_reasons"] = reasons
            rejected.append(record)
        else:
            accepted.append(record)
    (EXP / "raw").mkdir(exist_ok=True)
    (EXP / "raw" / "accepted_instructions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted), encoding="utf-8"
    )
    (EXP / "raw" / "rejected_instructions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rejected), encoding="utf-8"
    )
    summary = {"accepted": len(accepted), "rejected": len(rejected), "sources": len(bodies)}
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "filter_counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
