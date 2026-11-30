"""Bind chat decisions to frozen claims and replay current deterministic gates.

This is calibration evidence only. It never converts a machine claim into a
human-approved ontology assertion or silently overwrites an earlier run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_validation import Proposal, VERSION, calibration_report, digest, programmatic_checks


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def apply(packet: Path, decisions_path: Path, run: Path, out: Path):
    if out.exists():
        raise ValueError("Calibration replay already exists")
    frozen = read(packet)["cases"]
    decisions = read(decisions_path)
    labels = decisions["decisions"]
    if {row["case_id"] for row in frozen} != set(labels):
        raise ValueError("Decisions must cover the exact frozen V7 packet")
    sources = {row["source_id"]: row for row in read(run / "sources.json")}
    cases, outcomes = [], []
    for row in frozen:
        claim_id = row["claim_id"]
        result = read(run / "results" / f"{claim_id}.json")
        if any(result[key] != row[key] for key in ("claim_id", "source_id", "source_sha256", "claim")):
            raise ValueError("Calibration claim changed since review")
        source = sources[row["source_id"]]
        claim = Proposal.model_validate(row["claim"])
        if (claim_id != digest({"source": source["source_id"], "body": source["body_sha256"], "claim": claim.model_dump()})
                or hashlib.sha256(source["body"].encode()).hexdigest() != source["body_sha256"]):
            raise ValueError("Calibration source or proposal identity mismatch")
        label = labels[row["case_id"]]
        if label not in {"accept", "reject", "unsure"}:
            raise ValueError("Invalid human decision")
        cases.append({**row, "human_label": label, "reviewer": decisions["reviewer"],
                      "review_reference": decisions["review_reference"],
                      "label_scope": "calibration only; not human claim approval"})
        checks = programmatic_checks(source, claim)
        current = "automatic_pass_candidate" if result["decision"] == "automatic_pass_candidate" and checks["passed"] else "review_required"
        outcomes.append({**result, "case_id": row["case_id"], "version": VERSION,
                         "decision": current, "programmatic": checks, "rescreen_only": True})
    report = calibration_report(cases, outcomes)
    # The reviewed cases informed this very revision. Treat the replay as
    # development evidence, not a fresh independent validation estimate.
    report["assessment_scope"] = "post-hoc development replay on reviewed cases; not independent calibration"
    report["publication_allowed_from_this_replay"] = False
    manifest = {"version": "ontology-v7-review-replay.v1", "created_at": datetime.now(timezone.utc).isoformat(),
                "source_run": run.name, "review_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
                "decisions_sha256": hashlib.sha256(decisions_path.read_bytes()).hexdigest(),
                "validator_version": VERSION, "model_calls": 0}
    write(out / "manifest.json", manifest)
    write(out / "reviewed-cases.json", cases)
    write(out / "outcomes.json", outcomes)
    write(out / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(apply(args.packet, args.decisions, args.run, args.out), indent=2))
