#!/usr/bin/env python3
"""Run a new verifier version on frozen human-reviewed examples and proposals."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_validation import Proposal, RecordedModel, Settings, calibration_report, digest, verify_claim


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run(previous: Path, reviewed: Path, out: Path, reference: str):
    if out.exists():
        raise ValueError("Use a new experiment directory")
    prior_manifest = read(previous / "manifest.json")
    for name, expected in prior_manifest["code_hashes"].items():
        snapshot = previous / "config/source_snapshot" / name
        actual = sha(ROOT / name) if (ROOT / name).is_file() else None
        if actual != expected and (not snapshot.is_file() or sha(snapshot) != expected):
            raise ValueError("Prior extraction implementation changed since registration")
    cases = read(reviewed / "config/reviewed-cases.json")
    if len(cases) != 24 or sum(row.get("human_label") == "unsure" for row in cases) != 1:
        raise ValueError("Expected the nine historical cases and exact fifteen-item review batch")
    cases_by_id = {}
    for case in cases:
        if case["case_id"] in cases_by_id:
            raise ValueError("Duplicate reviewed claim identity")
        cases_by_id[case["case_id"]] = case
    sources = read(previous / "sources.json")
    source_by_id = {row["source_id"]: row for row in sources}
    candidates = []
    for path in sorted((previous / "results").glob("*.json")):
        if path.name.startswith("calibration-"):
            continue
        row = read(path)
        if row["claim_id"] not in cases_by_id:
            raise ValueError("Candidate has no exact human label in the frozen review ledger")
        candidates.append(row)
    if len(candidates) != 15:
        raise ValueError("Expected all fifteen original proposals")
    out.mkdir(parents=True)
    for name in ("config", "raw", "results", "metrics", "model-responses"):
        (out / name).mkdir()
    for source in sources:
        write(out / "config/sources" / (source["source_id"].replace(":", "_") + ".json"), source)
    write(out / "config/calibration-cases.json", cases)
    write(out / "sources.json", sources)
    write(out / "config/candidate-claims.json", candidates)
    code = ["research/ontology_validation.py", "research/ontology_publication.py",
            "tools/recalibrate_ontology_v5.py", "tools/import_ontology_calibration_review.py"]
    input_files = [previous / "manifest.json", previous / "sources.json",
                   reviewed / "config/reviewed-cases.json", reviewed / "raw/batch.json",
                   reviewed / "raw/display-decisions.json"]
    input_files.extend(sorted(path for path in (previous / "results").glob("*.json")))
    input_files.extend(sorted(path for path in (previous / "results").glob("calibration-*.json")))
    manifest = {
        "experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_commands": [sys.argv],
        "git": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "dirty": True},
        "input_hashes": {str(path.resolve()): sha(path) for path in input_files},
        "code_hashes": {name: sha(ROOT / name) for name in code},
        "source_catalogue_sha256": sha(previous / "sources.json"),
        "model": Settings().__dict__ if hasattr(Settings(), "__dict__") else {key: getattr(Settings(), key) for key in Settings.__dataclass_fields__},
        "human_review_reference": reference,
        "data": {"development_questions": "Kevin frozen 24-question set; five admitted-source pilot",
                 "calibration_cases": len(cases), "unsure_excluded_from_binary_confusion": True},
        "environment": {"python": sys.version, "hardware": platform.platform()},
        "execution_mode": "reverify only; extraction claims and source texts are immutable; verifier calls captured in model-responses/",
    }
    write(out / "manifest.json", manifest)
    model = RecordedModel(out / "model-responses")
    model.verify_identity()
    results = []
    for case in cases:
        source = source_by_id.get(case["source_id"])
        if not source:
            raise ValueError("Reviewed example references a source outside the frozen five-source catalogue")
        result = verify_claim(source, Proposal.model_validate(case["claim"]), model)
        result["case_id"] = case["case_id"]
        results.append(result)
        write(out / "results" / (digest(case) + ".json"), result)
    report = calibration_report(cases, results)
    report["human_labels_sha256"] = sha(reviewed / "config/reviewed-cases.json")
    report["decision_reference"] = reference
    report["candidate_review_count"] = len(candidates)
    report["limitations"] = [*report["limitations"],
                              "Verifier rules were revised after observing errors in this same small set; these results are development calibration, not independent held-out validation."]
    write(out / "metrics/calibration-report.json", report)
    confusion = []
    for case, result in zip(cases, results):
        confusion.append({"case_id": case["case_id"], "human_label": case["human_label"],
                          "machine_decision": result["decision"],
                          "false_pass": case["human_label"] == "reject" and result["decision"] == "automatic_pass_candidate",
                          "pending": case["human_label"] == "unsure"})
    write(out / "metrics/case-comparison.json", confusion)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    run(args.previous, args.reviewed, args.out, args.reference)


if __name__ == "__main__":
    main()
