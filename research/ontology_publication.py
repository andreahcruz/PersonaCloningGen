"""Calibration-bound automatic eligibility, with explicit machine provenance."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from research.ontology_validation import (
    DIMENSIONS, Proposal, Settings, VERSION, VERIFY_PROMPT,
    calibration_report, digest, programmatic_checks, active_dimensions,
)


def validate_automatic_evidence(payload: dict) -> list[dict]:
    """Recompute gates from frozen labels/results; never trust a passed boolean."""
    if payload.get("version") in {"ontology-contract-auto.v1", "ontology-contract-auto.v2"}:
        return validate_contract_automatic_evidence(payload)
    if payload.get("version") == "ontology-development-evidence.v1":
        return validate_development_evidence(payload)
    if payload.get("version") != "ontology-automatic-evidence.v1":
        raise ValueError("Unsupported automatic evidence version")
    identities = [case['case_id'] for case in payload['calibration_cases']]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate calibration case identities require explicit resolution")
    labeled = {case["case_id"] for case in payload["calibration_cases"] if case.get("human_label") in {"accept", "reject"}}
    if labeled - {row.get("case_id") for row in payload["calibration_results"]}:
        raise ValueError("Calibration has missing outcomes; failures cannot count as correct rejections")
    report = calibration_report(payload["calibration_cases"], payload["calibration_results"])
    if not report["passed"] or report != payload["calibration_report"]:
        raise ValueError("Automatic eligibility calibration has not passed or is stale")
    if report["settings"] != asdict(Settings()):
        raise ValueError("Automatic eligibility model/settings mismatch")
    if payload.get("verifier_prompt_sha256") != hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest():
        raise ValueError("Automatic eligibility verifier prompt mismatch")
    sources = {row["source_id"]: row for row in payload["sources"]}
    # A global calibration pass never overrides a human veto for the exact
    # proposition/evidence version. Unsure is pending review, not permission.
    vetoed = set()
    for case in payload["calibration_cases"]:
        if case.get("human_label") not in {"reject", "unsure"}:
            continue
        if not case.get("reviewer") or not case.get("review_reference"):
            raise ValueError("Human veto requires reviewer and review provenance")
        vetoed.add(case["case_id"])
        source = sources.get(case.get("source_id"))
        if source and case.get("claim"):
            vetoed.add(digest({"source": case["source_id"],
                               "body": case.get("source_sha256", source["body_sha256"]),
                               "claim": case["claim"]}))
    claims = []
    for result in payload["results"]:
        if result.get("decision") != "automatic_pass_candidate":
            continue
        if result.get("claim_id") in vetoed:
            continue
        source = sources[result["source_id"]]
        if source.get("author_status") != "human_admitted":
            continue
        claim = Proposal.model_validate(result["claim"])
        if not programmatic_checks(source, claim)["passed"]:
            raise ValueError("Automatic claim no longer passes programmatic validation")
        if (result.get("validation_origin") != "automated"
                or result.get("source_sha256") != source["body_sha256"]
                or result.get("claim_id") != digest({"source": source["source_id"], "body": source["body_sha256"], "claim": claim.model_dump()})
                or (result.get("verification") or {}).get("model_digest") != Settings().verifier_digest
                or result.get("verifier_prompt_sha256") != report["verifier_prompt_sha256"]):
            raise ValueError("Automatic claim identity or verification provenance mismatch")
        verdict = result.get("semantic") or {}
        active=active_dimensions(claim)
        if (any(verdict.get(name) != ("supported" if name in active else "not_applicable") for name in DIMENSIONS)
                or verdict.get("missing_qualifications")):
            raise ValueError("Automatic claim has uncertain or contradicted semantics")
        claims.append({**result, "source": source, "calibration_id": report["calibration_id"]})
    return claims


def validate_contract_automatic_evidence(payload: dict) -> list[dict]:
    """Validate a machine-only release without pretending it has human claim review.

    This policy is deliberately separate from the historical reviewed contract.
    It retains the independent semantic verdict as an additional automatic
    check because exact quote matching alone has produced false advice claims.
    """
    if payload.get("version") not in {"ontology-contract-auto.v1", "ontology-contract-auto.v2"}:
        raise ValueError("Unsupported automatic contract version")
    if payload.get("validation_scope") != "automatic_contract_checks_not_human_approved":
        raise ValueError("Automatic evidence scope is missing")
    if payload.get("validator_version") != VERSION:
        raise ValueError("Automatic validator version changed")
    if payload.get("verifier_prompt_sha256") != hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest():
        raise ValueError("Automatic verifier prompt changed")
    vetoes = payload.get("review_vetoes") or []
    if payload["version"] == "ontology-contract-auto.v2" and (
            len(vetoes) != 4 or len({row.get("claim_id") for row in vetoes}) != len(vetoes)
            or any(row.get("human_label") not in {"reject", "unsure"} or not row.get("reviewer")
                   or not row.get("review_reference") for row in vetoes)):
        raise ValueError("Historical human veto records are incomplete")
    veto_ids = {row["claim_id"] for row in vetoes}
    sources = payload.get("sources") or []
    by_source = {row["source_id"]: row for row in sources}
    if len(by_source) != len(sources) or not sources:
        raise ValueError("Automatic source identities are missing or duplicated")
    for source in sources:
        if (source.get("author_status") != "human_admitted" or source.get("split") != "train"
                or hashlib.sha256(source["body"].encode()).hexdigest() != source.get("body_sha256")
                or not source.get("chroma_ids")):
            raise ValueError("Automatic source admission, body, or Chroma mapping changed")
    rows = payload.get("results") or []
    if len({row["claim_id"] for row in rows}) != len(rows):
        raise ValueError("Automatic results have duplicate claim identities")
    claims = []
    for result in rows:
        if result.get("decision") != "automatic_pass_candidate":
            continue
        if result.get("claim_id") in veto_ids:
            raise ValueError("Previously rejected or uncertain claim cannot be automatically published")
        source = by_source.get(result.get("source_id"))
        if source is None:
            raise ValueError("Automatic claim has an unadmitted source")
        claim = Proposal.model_validate(result["claim"])
        checks = programmatic_checks(source, claim)
        if not checks["passed"] or checks != result.get("programmatic"):
            raise ValueError("Automatic claim failed current exact-evidence checks")
        if (result.get("validation_origin") != "automated"
                or result.get("source_sha256") != source["body_sha256"]
                or result.get("claim_id") != digest({"source": source["source_id"], "body": source["body_sha256"],
                                                     "claim": claim.model_dump()})
                or (result.get("verification") or {}).get("model_digest") != Settings().verifier_digest
                or result.get("verifier_prompt_sha256") != payload["verifier_prompt_sha256"]):
            raise ValueError("Automatic claim or verifier identity changed")
        verdict = result.get("semantic") or {}
        active = active_dimensions(claim)
        if (any(verdict.get(name) != ("supported" if name in active else "not_applicable") for name in DIMENSIONS)
                or verdict.get("missing_qualifications")):
            raise ValueError("Automatic claim has unsupported or uncertain semantics")
        claims.append({**result, "source": source, "calibration_id": None,
                       "validation_scope": payload["validation_scope"],
                       "validation_run_id": payload.get("validation_run_id")})
    return claims


def validate_development_evidence(payload: dict) -> list[dict]:
    """Explicitly experimental, post-hoc-screened evidence; not independent calibration."""
    if payload.get("version") != "ontology-development-evidence.v1":
        raise ValueError("Unsupported development evidence version")
    if payload.get("validation_scope") != "post_hoc_development_screening_not_independent":
        raise ValueError("Development evidence must disclose its non-independent scope")
    if payload.get("validator_version") != VERSION:
        raise ValueError("Development validator version mismatch")
    if payload.get("verifier_prompt_sha256") != hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest():
        raise ValueError("Development verifier prompt mismatch")
    sources = {row["source_id"]: row for row in payload["sources"]}
    if len(sources) != len(payload["sources"]):
        raise ValueError("Duplicate development source identity")
    cases = payload["review_cases"]
    if len({case["claim_id"] for case in cases}) != len(cases) or len(cases) != 8:
        raise ValueError("Expected eight distinct frozen review cases")
    labels = {case["claim_id"]: case["human_label"] for case in cases}
    if set(labels.values()) != {"accept", "reject"} or sum(label == "accept" for label in labels.values()) != 4:
        raise ValueError("Development review labels are incomplete or changed")
    if any(not case.get("reviewer") or not case.get("review_reference") for case in cases):
        raise ValueError("Development review provenance is missing")
    rows = payload["results"]
    if len(rows) != 69 or len({row["claim_id"] for row in rows}) != len(rows):
        raise ValueError("Development extraction results are incomplete or duplicated")
    by_id = {row["claim_id"]: row for row in rows}
    if set(labels) - set(by_id):
        raise ValueError("Reviewed claims are missing from the extraction results")
    if any((by_id[claim_id]["decision"] == "automatic_pass_candidate") != (label == "accept")
           for claim_id, label in labels.items()):
        raise ValueError("Development replay no longer matches recorded human decisions")
    claims = []
    for result in rows:
        if result.get("decision") != "automatic_pass_candidate":
            continue
        if result["claim_id"] in labels and labels[result["claim_id"]] != "accept":
            continue
        source = sources[result["source_id"]]
        claim = Proposal.model_validate(result["claim"])
        checks = programmatic_checks(source, claim)
        if source.get("author_status") != "human_admitted" or source.get("split") != "train":
            raise ValueError("Development source is not admitted train material")
        if hashlib.sha256(source["body"].encode()).hexdigest() != source["body_sha256"]:
            raise ValueError("Development source body changed")
        if not checks["passed"] or checks != result.get("programmatic"):
            raise ValueError("Development claim no longer passes exact evidence checks")
        if (result.get("validation_origin") != "automated"
                or result.get("source_sha256") != source["body_sha256"]
                or result.get("claim_id") != digest({"source": source["source_id"], "body": source["body_sha256"], "claim": claim.model_dump()})
                or result.get("verification", {}).get("model_digest") != Settings().verifier_digest
                or result.get("verifier_prompt_sha256") != payload["verifier_prompt_sha256"]):
            raise ValueError("Development claim identity or verifier provenance changed")
        verdict = result.get("semantic") or {}
        active = active_dimensions(claim)
        if (any(verdict.get(name) != ("supported" if name in active else "not_applicable") for name in DIMENSIONS)
                or verdict.get("missing_qualifications")):
            raise ValueError("Development claim has uncertain semantics")
        claims.append({**result, "source": source,
                       "calibration_id": None,
                       "validation_scope": payload["validation_scope"],
                       "validation_run_id": payload["validation_run_id"]})
    if len(claims) != 4:
        raise ValueError("Development claim count changed")
    return claims


def build_automatic_evidence(directory: Path, calibration_path: Path) -> dict:
    sources = json.loads((directory / "sources.json").read_text())
    saved = json.loads(calibration_path.read_text())
    default_cases = directory / "config" / "calibration-cases.json"
    if not default_cases.exists():
        default_cases = directory / "calibration-cases.json"
    cases = json.loads(Path(saved.get("cases_file", default_cases)).read_text())
    # Support both the v4 layout (calibration-* result names) and newer
    # versioned rechecks where each frozen calibration case has one result.
    all_records = [json.loads(path.read_text()) for path in sorted((directory / "results").glob("*.json"))]
    results_by_case = {row["case_id"]: row for row in all_records if row.get("case_id")}
    calibration_results = [results_by_case[case["case_id"]] for case in cases
                           if case["case_id"] in results_by_case]
    # Ensure all frozen calibration examples, including unresolved items, have
    # their original machine outcomes retained in the calibration identity.
    expected_case_ids = {case["case_id"] for case in cases if case.get("human_label") in {"accept", "reject"}}
    if expected_case_ids - set(results_by_case):
        raise ValueError("Calibration results missing labeled case outcomes")
    report = calibration_report(cases, calibration_results)
    mismatched = any(
        (saved.get(key)[:len(value)] != value if key == "limitations" and isinstance(saved.get(key), list)
         else saved.get(key) != value)
        for key, value in report.items()
    )
    if mismatched or saved.get("failures"):
        raise ValueError("Calibration report does not reproduce or has unresolved failures")
    results = [row for path, row in zip(sorted((directory / "results").glob("*.json")), all_records)
               if not path.name.startswith("calibration-") or row.get("case_id")]
    payload = {"version": "ontology-automatic-evidence.v1", "sources": sources,
               "results": results, "calibration_cases": cases, "calibration_results": calibration_results,
               "calibration_report": report, "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
               "limitations": ["Model-validated evidence is distinct from human-approved evidence.",
                               "Exact spans and a calibrated verifier do not guarantee truth or exhaustive coverage."]}
    validate_automatic_evidence(payload)
    return payload


def expand_mapping(mapping: dict, automatic: dict) -> dict:
    """Create a new mapping artifact; preserve all original human claim rows."""
    claims = validate_automatic_evidence(automatic)
    rows = list(mapping["assertions"])
    for item in claims:
        source, claim = item["source"], item["claim"]
        rows.append({
            "assertion_id": "automatic:" + item["claim_id"], "claim": claim["text"], "support_quote": claim["quote"],
            "support_type": "passage", "document_id": source["source_id"], "source_url": source["url"],
            "source_type": "blog", "publication_date": source.get("date"), "chroma_ids": source["chroma_ids"],
            "validation_origin": "automated", "calibration_id": item["calibration_id"],
            **({"validation_scope": item["validation_scope"], "validation_run_id": item["validation_run_id"]}
               if item.get("validation_scope") else {}),
            "structured_claim": claim,
            "source_body_sha256": source["body_sha256"], "start": item["programmatic"]["start"], "end": item["programmatic"]["end"],
        })
    # Exclude directly conflicting recommendations and numeric observations.
    # This is a conservative lexical check; it does not detect every paraphrase.
    seen = {}
    for item in claims:
        claim = item["claim"]
        key = digest({"subject": claim["subject"].casefold(), "object": re.sub(r"\W+", " ", claim["object"].casefold()),
                      "conditions": claim["conditions"], "time": claim["time"]})
        seen.setdefault(key, []).append(item)
    excluded = set()
    for items in seen.values():
        predicates = {item["claim"]["predicate"] for item in items}
        quantities = {digest(item["claim"]["quantities"]) for item in items if item["claim"]["quantities"]}
        if {"recommends", "discourages"}.issubset(predicates) or len(quantities) > 1:
            excluded.update("automatic:" + item["claim_id"] for item in items)
    # Exact proposition duplicates do not count as extra meaningful claims.
    unique, filtered = set(), []
    for row in rows:
        key = (row["document_id"], re.sub(r"\W+", " ", row["claim"].casefold()).strip())
        if row["assertion_id"] not in excluded and key not in unique:
            unique.add(key)
            filtered.append(row)
    return {**mapping, "assertions": filtered,
            "admitted_chroma_ids": sorted(set(mapping["admitted_chroma_ids"]) | {row_id for item in claims for row_id in item["source"]["chroma_ids"]}),
            "automatic_conflicts": sorted(excluded), "automatic_evidence_sha256": digest(automatic)}
