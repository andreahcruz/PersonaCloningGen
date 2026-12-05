"""Replay v9 invalid advice with deterministic subject-field normalization.

Only the structured subject field changes, and only when the original model
already wrote an explicit Jason-Lemkin advice proposition and speaker. The
claim wording, evidence span IDs, action, conditions, time, and quantities are
unchanged. Full programmatic and semantic validation runs again.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

from research.ontology_validation import RecordedModel, Settings, expand_span_proposal, windows
from research.ontology_validation_v9 import VERSION, verify_claim_v9
from tools.ontology_extraction_v9 import TypedSpanClaim

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def normalize(proposal: TypedSpanClaim) -> TypedSpanClaim | None:
    if (proposal.predicate not in {"recommends", "discourages"}
            or proposal.speaker != "Jason Lemkin"
            or not proposal.text.startswith(f"Jason Lemkin {proposal.predicate} ")
            or proposal.subject == "Jason Lemkin"):
        return None
    return TypedSpanClaim.model_validate({**proposal.model_dump(), "subject": "Jason Lemkin"})


def run(original: Path, out: Path, model=None) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a recorded replay")
    manifest = json.loads((original / "manifest.json").read_text())
    sources_path = original / "config" / "sources.json"
    invalid_path = original / "raw" / "invalid-candidates.json"
    if (manifest.get("validator_version") != VERSION
            or manifest.get("source_catalog_sha256") != _sha(sources_path)):
        raise ValueError("Original extraction identity changed")
    sources = json.loads(sources_path.read_text())
    source_by_id = {source["source_id"]: source for source in sources}
    invalid = json.loads(invalid_path.read_text())
    if len({source["source_id"] for source in sources}) != len(sources):
        raise ValueError("Ambiguous original source catalog")
    client = model or RecordedModel(out / "raw" / "model-responses")
    client.verify_identity()
    out.mkdir(parents=True)
    _write(out / "config" / "sources.json", sources)
    _write(out / "manifest.json", {
        "experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "original_run": original.name,
        "original_manifest_sha256": _sha(original / "manifest.json"),
        "original_invalid_sha256": _sha(invalid_path),
        "source_catalog_sha256": _sha(sources_path),
        "validator_version": VERSION, "normalization": "advice-subject-field-only.v1",
        "model_settings": Settings().__dict__, "candidate_only": True,
        "code_sha256": {name: _sha(ROOT / name) for name in (
            "research/ontology_validation.py", "research/ontology_validation_v9.py",
            "tools/replay_ontology_advice_subjects.py")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "environment": {"python": sys.version, "platform": platform.platform()},
    })
    results, withheld = [], []
    originals = {path.stem for path in (original / "raw" / "results").glob("*.json")}
    for item in invalid:
        proposal = TypedSpanClaim.model_validate(item["proposal"])
        repaired = normalize(proposal)
        if repaired is None:
            withheld.append({"source_id": item["source_id"], "window": item["window"],
                             "reason": "not_a_safe_structural_normalization", "original": item})
            continue
        source = source_by_id[item["source_id"]]
        window_list = list(windows(source["body"], Settings()))
        if item["window"] >= len(window_list):
            raise ValueError("Original extraction window no longer exists")
        _start, _end, excerpt = window_list[item["window"]]
        try:
            claim = expand_span_proposal(repaired, excerpt)
            result = verify_claim_v9(source, claim, client)
        except ValueError as error:
            withheld.append({"source_id": item["source_id"], "window": item["window"],
                             "reason": str(error), "original": item})
            continue
        if result["claim_id"] in originals or (out / "raw" / "results" / f"{result['claim_id']}.json").exists():
            withheld.append({"source_id": item["source_id"], "window": item["window"],
                             "reason": "duplicate_existing_claim", "original": item})
            continue
        result.update({"normalization": {"protocol": "advice-subject-field-only.v1",
                                          "original_subject": proposal.subject,
                                          "original_extraction": item["extraction"]},
                       "runtime_eligible": False, "human_approved": False})
        _write(out / "raw" / "results" / f"{result['claim_id']}.json", result)
        results.append(result)
    _write(out / "raw" / "withheld.json", withheld)
    summary = {"sources": len(sources), "original_invalid_candidates": len(invalid),
               "normalized_candidates": len(results),
               "automatic_pass_candidates": sum(row["decision"] == "automatic_pass_candidate" for row in results),
               "review_required": sum(row["decision"] == "review_required" for row in results),
               "automatic_reject": sum(row["decision"] == "automatic_reject" for row in results),
               "withheld": len(withheld), "candidates": len(results),
               "failures": 0, "invalid_candidates": 0, "model_calls": client.calls,
               "runtime_eligible": 0}
    _write(out / "metrics" / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.original, args.out), indent=2))
