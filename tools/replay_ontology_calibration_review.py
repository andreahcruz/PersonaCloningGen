#!/usr/bin/env python3
"""Record explicit batch decisions and score frozen outcomes without model calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_validation import calibration_report, digest
from tools.import_ontology_calibration_review import import_labels


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def replay(run: Path, batch_path: Path, decisions_path: Path, out: Path,
           reviewer: str, reference: str):
    if out.exists():
        raise ValueError("Use a new experiment directory; prior reviews remain immutable")
    manifest = read(run / "manifest.json")
    for name, expected in manifest["code_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen verifier implementation changed; do not silently rescore")
    batch = read(batch_path)
    decisions = read(decisions_path)
    if set(decisions) != {row["display_id"] for row in batch}:
        raise ValueError("Decisions must cover the exact batch, including unsure items")
    if not reviewer.strip() or not reference.strip():
        raise ValueError("Reviewer and actual review reference required")
    resolved, outcomes, comparison = [], [], []
    inputs = [batch_path, decisions_path, run / "manifest.json", run / "calibration-cases.json"]
    historical = {}
    for path in sorted((run / "results").glob("calibration-*.json")):
        row = read(path)
        key = row["case_id"]
        if key in historical and historical[key] != row:
            raise ValueError("Conflicting frozen calibration outcomes")
        historical[key] = row
        inputs.append(path)
    outcomes.extend(historical.values())
    for entry in batch:
        label = decisions[entry["display_id"]]
        if label not in {"accept", "reject", "unsure"}:
            raise ValueError("Unknown human decision")
        path = run / "results" / (entry["claim_id"] + ".json")
        row = read(path)
        expected = digest({"source": row["source_id"], "body": row["source_sha256"], "claim": row["claim"]})
        if (entry["claim_id"] != expected or entry["claim_id"] != row["claim_id"]
                or entry["claim"] != row["claim"] or entry["source_id"] != row["source_id"]
                or entry["source_sha256"] != row["source_sha256"]):
            raise ValueError("Review batch does not match exact frozen claim/evidence version")
        resolved.append({"claim_id": row["claim_id"], "label": label,
                         "reviewer": reviewer, "reference": reference})
        outcomes.append({**row, "case_id": row["claim_id"]})
        comparison.append({"display_id": entry["display_id"], "claim_id": row["claim_id"],
                           "human_label": label, "recorded_automatic_decision": row["decision"],
                           "false_pass": label == "reject" and row["decision"] == "automatic_pass_candidate",
                           "review_pending": label == "unsure"})
        inputs.append(path)
    out.mkdir(parents=True)
    for folder in ("config", "raw", "metrics"):
        (out / folder).mkdir()
    code = ["tools/replay_ontology_calibration_review.py", "tools/import_ontology_calibration_review.py",
            "research/ontology_validation.py"]
    write(out / "manifest.json", {
        "experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_commands": [sys.argv], "git": {"commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "dirty": True},
        "inputs": {str(path.resolve()): sha(path) for path in inputs},
        "code_hashes": {name: sha(ROOT / name) for name in code},
        "model": manifest["model"], "inference": "offline replay only; zero model calls",
        "environment": {"python": sys.version, "hardware": platform.platform()},
        "outputs": {"raw": "raw/", "metrics": "metrics/calibration-report.json", "warnings_and_failures": "notes.md"},
    })
    shutil.copyfile(batch_path, out / "raw/batch.json")
    shutil.copyfile(decisions_path, out / "raw/display-decisions.json")
    write(out / "raw/resolved-decisions.json", resolved)
    imported = import_labels(run, resolved, out / "config/reviewed-cases.json")
    cases = read(out / "config/reviewed-cases.json")
    report = calibration_report(cases, outcomes)
    write(out / "raw/frozen-outcomes.json", outcomes)
    write(out / "metrics/calibration-report.json", report)
    write(out / "metrics/decision-comparison.json", comparison)
    counts = {label: sum(row["human_label"] == label for row in comparison)
              for label in ("accept", "reject", "unsure")}
    summary = {**imported, "batch_decisions": counts, "tp": report["tp"], "fp": report["fp"],
               "tn": report["tn"], "fn": report["fn"], "precision": report["precision"],
               "automatic_publication_allowed": report["passed"], "new_model_calls": 0,
               "false_passes": [row["display_id"] for row in comparison if row["false_pass"]],
               "scope": "Development calibration; unsure excluded from binary labels; no ontology release changed"}
    write(out / "metrics/summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "batch", "decisions", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.run, args.batch, args.decisions, args.out,
                            args.reviewer, args.reference), indent=2))


if __name__ == "__main__":
    main()
