"""Audit second-pass candidates without publishing or approving them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.ontology_validation import Proposal, programmatic_checks


def audit(release_evidence: Path, runs: list[Path], source_catalog: Path | None = None) -> dict:
    prior = json.loads(release_evidence.read_text(encoding="utf-8"))["results"]
    sources = ({row["source_id"]: row for row in json.loads(source_catalog.read_text(encoding="utf-8"))}
               if source_catalog else {})
    published_evidence = {
        (row["source_id"], row["programmatic"].get("quote_sha256")): row["claim_id"]
        for row in prior if row["decision"] == "automatic_pass_candidate"
    }
    seen = dict(published_evidence)
    candidates = []
    for run in runs:
        for path in sorted((run / "results").glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            key = (row["source_id"], row["programmatic"].get("quote_sha256"))
            passed = row["decision"] == "automatic_pass_candidate"
            duplicate_of = seen.get(key) if passed else None
            if passed and not duplicate_of:
                seen[key] = row["claim_id"]
            current_checks = (programmatic_checks(sources[row["source_id"]], Proposal.model_validate(row["claim"]))
                              if sources else None)
            candidates.append({
                "run": run.name,
                "claim_id": row["claim_id"],
                "source_id": row["source_id"],
                "text": row["claim"]["text"],
                "decision": row["decision"],
                "same_evidence_as": duplicate_of,
                "current_policy_pass": current_checks["passed"] if current_checks else None,
                "current_policy_issues": current_checks["issues"] if current_checks else None,
                "publication_status": "unpublished",
            })
    novel = [row for row in candidates if row["decision"] == "automatic_pass_candidate"
             and not row["same_evidence_as"] and row["current_policy_pass"] is not False]
    return {
        "candidate_count": len(candidates),
        "automatic_pass_candidate_count": sum(row["decision"] == "automatic_pass_candidate" for row in candidates),
        "same_evidence_duplicate_count": sum(bool(row["same_evidence_as"]) for row in candidates),
        "new_policy_demotions": sum(row["decision"] == "automatic_pass_candidate" and row["current_policy_pass"] is False
                                    for row in candidates),
        "novel_pass_candidates": novel,
        "published_from_runs": 0,
        "note": "Matching source and quotation is a conservative same-evidence flag, not semantic adjudication. Novel candidates remain unpublished pending release-policy checks.",
        "candidates": candidates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-evidence", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--source-catalog", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.release_evidence, args.runs, args.source_catalog), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(report)
    else:
        print(report)
