"""Combine recorded ontology candidates into a new conservative release input.

Historical runs remain immutable. Same-source, same-evidence duplicates and
same-scope conflicts are withheld before the release builder is invoked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

from research.ontology_validation import VERSION


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _scope(row: dict) -> tuple:
    claim = row["claim"]
    return (claim["subject"].casefold(), re.sub(r"\W+", " ", claim["object"].casefold()).strip(),
            tuple(claim["conditions"]), claim["time"])


def _unsafe_advice_shape(row: dict) -> bool:
    """Withhold malformed observation-as-advice propositions from a new release."""
    claim = row["claim"]
    if claim["predicate"] not in {"recommends", "discourages"}:
        return False
    object_text = claim["object"].strip().casefold()
    return (not re.match(r"^[a-z][a-z'-]*ing\b", object_text)
            or bool(re.match(r"^(?:you|they|we|if|it|there)\b", object_text)))


def merge(prior: Path, addition: Path, out: Path, veto_review: Path | None = None) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a screening experiment")
    prior_manifest = json.loads((prior / "manifest.json").read_text())
    addition_manifest = json.loads((addition / "manifest.json").read_text())
    if (prior_manifest.get("validator_version") != VERSION
            or addition_manifest.get("evaluation", {}).get("judge_config", {}).get("validator_version") != VERSION
            or sha(prior / "sources.json") != sha(addition / "config" / "sources.json")):
        raise ValueError("Frozen source catalog or validator identity differs")
    prior_rows = [json.loads(path.read_text()) for path in sorted((prior / "results").glob("*.json"))]
    new_rows = [json.loads(path.read_text()) for path in sorted((addition / "raw" / "results").glob("*.json"))]
    if len(prior_rows) != json.loads((prior / "summary.json").read_text())["claims"]:
        raise ValueError("Historical screening result count changed")
    if len(new_rows) != json.loads((addition / "metrics" / "summary.json").read_text())["candidates"]:
        raise ValueError("New extraction result count changed")
    selected = {row["claim_id"]: {**row} for row in prior_rows}
    reasons: dict[str, str] = {}
    for row in new_rows:
        if row["claim_id"] in selected:
            reasons[row["claim_id"]] = "exact_duplicate_of_historical_candidate"
            continue
        selected[row["claim_id"]] = {**row}
    for row in selected.values():
        if row["decision"] == "automatic_pass_candidate" and _unsafe_advice_shape(row):
            row["decision"] = "review_required"
            reasons[row["claim_id"]] = "malformed_observation_as_advice"
    if veto_review:
        cases = json.loads((veto_review / "cases.json").read_text())["cases"]
        decisions = json.loads((veto_review / "andrea-decisions-20261129.json").read_text())["decisions"]
        vetoed_evidence = {(case["source_id"], hashlib.sha256(case["claim"]["quote"].encode()).hexdigest())
                           for case in cases if decisions.get(case["case_id"]) in {"reject", "unsure"}}
        if len(vetoed_evidence) != 4:
            raise ValueError("Expected four frozen rejected or uncertain evidence bindings")
        for row in selected.values():
            if (row["decision"] == "automatic_pass_candidate"
                    and (row["source_id"], row["programmatic"]["quote_sha256"]) in vetoed_evidence):
                row["decision"] = "review_required"
                reasons[row["claim_id"]] = "human_vetoed_evidence_binding"
    # A near-duplicate may paraphrase the same quote. The first prior pass is
    # retained, but a new pass from identical evidence cannot inflate coverage.
    by_evidence: dict[tuple, list[dict]] = {}
    for row in selected.values():
        if row["decision"] == "automatic_pass_candidate":
            by_evidence.setdefault((row["source_id"], row["programmatic"]["quote_sha256"]), []).append(row)
    prior_ids = {row["claim_id"] for row in prior_rows}
    for group in by_evidence.values():
        if len(group) > 1:
            keeper = min(group, key=lambda row: (row["claim_id"] not in prior_ids, row["claim_id"]))
            for row in group:
                if row is not keeper:
                    row["decision"] = "review_required"
                    reasons[row["claim_id"]] = "same_source_evidence_duplicate"
    by_scope: dict[tuple, list[dict]] = {}
    for row in selected.values():
        if row["decision"] == "automatic_pass_candidate":
            by_scope.setdefault(_scope(row), []).append(row)
    for group in by_scope.values():
        predicates = {row["claim"]["predicate"] for row in group}
        quantities = {json.dumps(row["claim"]["quantities"], sort_keys=True) for row in group
                      if row["claim"]["quantities"]}
        if {"recommends", "discourages"}.issubset(predicates) or len(quantities) > 1:
            for row in group:
                row["decision"] = "review_required"
                reasons[row["claim_id"]] = "same_scope_conflict_all_withheld"
    out.mkdir(parents=True)
    shutil.copyfile(prior / "sources.json", out / "sources.json")
    for row in selected.values():
        write_new(out / "results" / f"{row['claim_id']}.json", row)
    manifest = {"experiment_id": out.name, "timestamp": datetime.now(timezone.utc).isoformat(),
                "kind": "deterministic conservative merge; zero model calls; no publication",
                "source_catalog_sha256": sha(out / "sources.json"), "validator_version": VERSION,
                "prior_experiment": prior.name, "addition_experiment": addition.name,
                "prior_manifest_sha256": sha(prior / "manifest.json"),
                "addition_manifest_sha256": sha(addition / "manifest.json"),
                "veto_review_sha256": sha(veto_review / "andrea-decisions-20261129.json") if veto_review else None,
                "result_count": len(selected)}
    write_new(out / "manifest.json", manifest)
    summary = {"claims": len(selected), "prior_candidates": sum(row["decision"] == "automatic_pass_candidate" for row in prior_rows),
               "current_candidates": sum(row["decision"] == "automatic_pass_candidate" for row in selected.values()),
               "novel_candidates": sum(row["decision"] == "automatic_pass_candidate" and row["claim_id"] not in prior_ids
                                       for row in selected.values()),
               "sent_to_review": sum(row["decision"] == "review_required" for row in selected.values()),
               "rejected": sum(row["decision"] == "automatic_reject" for row in selected.values()),
               "quarantine_reasons": reasons, "model_calls": 0, "runtime_eligible": 0,
               "limitation": "Merged pass candidates still require independent release validation; no human approval is inferred."}
    write_new(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--addition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--veto-review", type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(args.prior, args.addition, args.out, veto_review=args.veto_review), indent=2))
