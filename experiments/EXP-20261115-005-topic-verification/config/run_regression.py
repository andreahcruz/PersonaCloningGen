"""Development check. Uses already labeled posts. Does not draw a new sample."""
from __future__ import annotations

import json
from pathlib import Path

from classify_content import classify
from verify_topic import ollama, normalize, prompt_sha

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
FRESH = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/fresh_v4_packets.jsonl"
REGRESSION = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/regression_packets.jsonl"
EXPECT_REJECT = {
    "holdout-x-short_observation-01",
    "holdout-x-original_argument-01",
    "holdout-x-authentic_question-01",
    "holdout-linkedin-original_argument-04",
}
EXPECT_ACCEPT = {
    "holdout-linkedin-original_argument-01",
    "holdout-x-original_argument-02",
    "holdout-x-original_argument-03",
    "holdout-x-authentic_question-04",
    "regression-x-010",
    "regression-x-050",
}
CLASS_EXPECT = {
    "linkedin:962": "original_argument",
    "x:2087": "original_argument",
    "linkedin:151": "job_ad",
    "x:2664": "job_ad",
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    counts = {"blog": 0, "linkedin": 0, "x": 0}
    by_id = {}
    for row in read_jsonl(ADMITTED):
        if row["split"] == "train":
            counts[row["source"]] = counts.get(row["source"], 0) + 1
            if row["id"] in CLASS_EXPECT:
                by_id[row["id"]] = row
    print("train", counts)
    class_rows = []
    for doc_id, expected in CLASS_EXPECT.items():
        got = classify(by_id[doc_id]["body"], by_id[doc_id])["content_class"]
        class_rows.append({"id": doc_id, "expected": expected, "got": got, "match": got == expected})
        print("class", doc_id, expected, got)
    wanted = EXPECT_REJECT | EXPECT_ACCEPT
    packets = []
    for path in (FRESH, REGRESSION):
        for row in read_jsonl(path):
            if row["pilot_id"] in wanted:
                packets.append(row)
    results = []
    for row in packets:
        raw = ollama(row["body"], row["topic"])
        verdict = normalize(raw["parsed"])
        expected = "REJECT" if row["pilot_id"] in EXPECT_REJECT else "ACCEPT"
        results.append({
            "pilot_id": row["pilot_id"],
            "source_document_id": row["source_document_id"],
            "topic": row["topic"],
            "expected": expected,
            "match": verdict["verifier_decision"] == expected,
            "verifier_model": raw["model"],
            "verifier_prompt_sha256": prompt_sha(),
            **verdict,
        })
        print(row["pilot_id"], expected, verdict["verifier_decision"], verdict["verifier_reasons"], flush=True)
    out = {
        "classifier_checks": class_rows,
        "verifier": results,
        "reject_matches": sum(item["match"] for item in results if item["expected"] == "REJECT"),
        "accept_matches": sum(item["match"] for item in results if item["expected"] == "ACCEPT"),
    }
    (OUT / "metrics" / "regression.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
