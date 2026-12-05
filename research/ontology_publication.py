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
from research.ontology_validation_v9 import VERSION as V9_VERSION, programmatic_checks_v9
from research.ontology_validation_v11 import VERSION as V11_VERSION, ProposalV11, programmatic_checks_v11
from research.ontology_advice_anchor import VERSION as ADVICE_SCREEN_VERSION, screen_pass_candidates


def validate_automatic_evidence(payload: dict) -> list[dict]:
    """Recompute gates from frozen labels/results; never trust a passed boolean."""
    if payload.get("version") == "ontology-contract-auto.v5":
        return validate_observation_automatic_evidence(payload)
    if payload.get("version") == "ontology-contract-auto.v3":
        return validate_coverage_automatic_evidence(payload)
    if payload.get("version") == "ontology-contract-auto.v4":
        return validate_screened_automatic_evidence(payload)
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


def validate_coverage_automatic_evidence(payload: dict) -> list[dict]:
    """v9 claims plus the unchanged, independently revalidated v8 release.

    Machine eligibility is not a human approval. Every published result must
    reproduce its programmatic and semantic checks from the recorded version.
    """
    if (payload.get("validation_scope") != "automatic_contract_checks_not_human_approved"
            or payload.get("validator_version") != V9_VERSION
            or payload.get("verifier_prompt_sha256") != hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()):
        raise ValueError("v9 automatic evidence policy or verifier changed")
    legacy = payload.get("legacy_evidence")
    if not isinstance(legacy, dict) or legacy.get("version") != "ontology-contract-auto.v2":
        raise ValueError("Historical v8 evidence is absent or changed")
    old_claims = validate_contract_automatic_evidence(legacy)
    sources = payload.get("sources") or []
    by_source = {row["source_id"]: row for row in sources}
    if len(by_source) != len(sources) or not sources:
        raise ValueError("v9 source identities are missing or duplicated")
    for source in sources:
        if (source.get("author_status") not in {"human_admitted", "dataset_attributed_unverified"}
                or source.get("split") != "train" or not source.get("chroma_ids")
                or hashlib.sha256(source["body"].encode()).hexdigest() != source.get("body_sha256")):
            raise ValueError("v9 source identity, admission, or frozen body changed")
    rows = payload.get("results") or []
    if len({row["claim_id"] for row in rows}) != len(rows):
        raise ValueError("v9 results have duplicate claim identities")
    veto_ids = {row["claim_id"] for row in legacy["review_vetoes"]}
    veto_text = set()
    for row in legacy["results"]:
        if row["claim_id"] in veto_ids:
            veto_text.add((row["source_id"], re.sub(r"\W+", " ", row["claim"]["text"].casefold()).strip()))
    accepted = list(old_claims)
    seen_ids = {row["claim_id"] for row in old_claims}
    for result in rows:
        if result.get("decision") != "automatic_pass_candidate":
            continue
        source = by_source.get(result.get("source_id"))
        if source is None:
            raise ValueError("v9 claim source is not admitted")
        claim = Proposal.model_validate(result["claim"])
        identity = digest({"source": source["source_id"], "body": source["body_sha256"],
                           "claim": claim.model_dump()})
        normalized = (source["source_id"], re.sub(r"\W+", " ", claim.text.casefold()).strip())
        if result["claim_id"] in veto_ids or normalized in veto_text:
            raise ValueError("Historical human-vetoed claim cannot be republished")
        checks = programmatic_checks_v9(source, claim)
        if checks != result.get("programmatic") or not checks["passed"]:
            raise ValueError("v9 claim fails current exact-evidence checks")
        if (result.get("version") != V9_VERSION or result.get("validation_origin") != "automated"
                or result.get("human_approved") is True or result.get("reviewer")
                or result.get("source_sha256") != source["body_sha256"]
                or result["claim_id"] != identity
                or (result.get("verification") or {}).get("model_digest") != Settings().verifier_digest
                or result.get("verifier_prompt_sha256") != payload["verifier_prompt_sha256"]):
            raise ValueError("v9 claim or semantic verifier provenance changed")
        verdict = result.get("semantic") or {}
        active = active_dimensions(claim)
        if (any(verdict.get(name) != ("supported" if name in active else "not_applicable") for name in DIMENSIONS)
                or verdict.get("missing_qualifications")):
            raise ValueError("v9 claim has unsupported or uncertain semantics")
        passage_ids = result.get("passage_chroma_ids")
        if not isinstance(passage_ids, list) or len(passage_ids) != len(set(passage_ids)):
            raise ValueError("v9 passage binding is absent or duplicated")
        if set(passage_ids) - set(source["chroma_ids"]):
            raise ValueError("v9 passage binding uses a row outside the admitted source")
        if not passage_ids:
            continue  # Valid document-level claim; never give it to the writer.
        # Extra publication gate for typed observations: the quote itself
        # must name the real subject and every quantity must bind to it.
        # A nearby mention elsewhere in the article is not enough.
        if claim.predicate in {"has_metric", "has_role"}:
            if claim.subject.casefold() not in claim.quote.casefold():
                continue
            if claim.predicate == "has_metric" and any(
                    quantity.subject.casefold() != claim.subject.casefold() for quantity in claim.quantities):
                continue
        if result["claim_id"] in seen_ids:
            continue
        seen_ids.add(result["claim_id"])
        accepted.append({**result, "source": source, "calibration_id": None,
                         "validation_scope": payload["validation_scope"],
                         "validation_run_id": payload.get("validation_run_id")})
    return accepted


def validate_screened_automatic_evidence(payload: dict) -> list[dict]:
    """A separately versioned, deterministic screen on new v9 candidates.

    The historical v8 policy and raw extraction decisions are unchanged.
    Withheld candidates remain in the authoritative JSON for audit.
    """
    screen = payload.get("publication_screen") or {}
    screen_path = Path(__file__).with_name("ontology_advice_anchor.py")
    if (screen.get("version") != ADVICE_SCREEN_VERSION
            or screen.get("code_sha256") != hashlib.sha256(screen_path.read_bytes()).hexdigest()):
        raise ValueError("Automatic publication screen identity changed")
    observed = screen_pass_candidates(payload.get("results") or [])
    if screen.get("withheld_claims") != observed:
        raise ValueError("Automatic publication screen results are missing or changed")
    claims = validate_coverage_automatic_evidence(payload)
    return [item for item in claims if item["claim_id"] not in observed]


def validate_observation_automatic_evidence(payload: dict) -> list[dict]:
    """Validate v11 additions without changing eligibility of the v4 archive."""
    if (payload.get("validation_scope") != "automatic_contract_checks_not_human_approved"
            or payload.get("validator_version") != V11_VERSION
            or payload.get("verifier_prompt_sha256") != hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()):
        raise ValueError("v11 evidence policy or verifier changed")
    previous = payload.get("previous_evidence")
    if not isinstance(previous, dict) or previous.get("version") != "ontology-contract-auto.v4":
        raise ValueError("Verified v4 evidence archive is missing")
    old_claims = validate_automatic_evidence(previous)
    sources = payload.get("sources") or []
    by_source = {row["source_id"]: row for row in sources}
    if not sources or len(by_source) != len(sources):
        raise ValueError("v11 sources are missing or duplicated")
    for source in sources:
        if (source.get("author_status") not in {"human_admitted", "dataset_attributed_unverified"}
                or source.get("split") != "train" or not source.get("chroma_ids")
                or hashlib.sha256(source["body"].encode()).hexdigest() != source.get("body_sha256")):
            raise ValueError("v11 source admission or frozen body changed")
    rows = payload.get("results") or []
    if len({row["claim_id"] for row in rows}) != len(rows):
        raise ValueError("v11 results have duplicate identities")
    old_ids = {row["claim_id"] for row in old_claims}
    vetoes = (previous.get("legacy_evidence") or {}).get("review_vetoes") or []
    veto_ids = {row["claim_id"] for row in vetoes}
    old_results = (previous.get("legacy_evidence") or {}).get("results") or []
    veto_text = {(row["source_id"], re.sub(r"\W+", " ", row["claim"]["text"].casefold()).strip())
                 for row in old_results if row["claim_id"] in veto_ids}
    accepted = list(old_claims)
    for result in rows:
        if result.get("decision") != "automatic_pass_candidate":
            continue
        source = by_source.get(result.get("source_id"))
        if source is None:
            raise ValueError("v11 claim source is not admitted")
        claim = ProposalV11.model_validate(result["claim"])
        identity = digest({"source": source["source_id"], "body": source["body_sha256"],
                           "claim": claim.model_dump()})
        normalized = (source["source_id"], re.sub(r"\W+", " ", claim.text.casefold()).strip())
        if result["claim_id"] in veto_ids or normalized in veto_text:
            raise ValueError("Historical human veto cannot become automatically eligible")
        checks = programmatic_checks_v11(source, claim)
        if checks != result.get("programmatic") or not checks["passed"]:
            raise ValueError("v11 claim fails exact source checks")
        if (result.get("version") != V11_VERSION or result.get("validation_origin") != "automated"
                or result.get("human_approved") is True or result.get("reviewer")
                or result.get("source_sha256") != source["body_sha256"]
                or result["claim_id"] != identity
                or (result.get("verification") or {}).get("model_digest") != Settings().verifier_digest
                or result.get("verifier_prompt_sha256") != payload["verifier_prompt_sha256"]):
            raise ValueError("v11 claim or verifier provenance changed")
        verdict = result.get("semantic") or {}
        active = active_dimensions(claim)
        if (any(verdict.get(name) != ("supported" if name in active else "not_applicable")
                for name in DIMENSIONS) or verdict.get("missing_qualifications")):
            raise ValueError("v11 claim has uncertain or contradicted semantics")
        passage_ids = result.get("passage_chroma_ids")
        if (not isinstance(passage_ids, list) or len(passage_ids) != len(set(passage_ids))
                or set(passage_ids) - set(source["chroma_ids"])):
            raise ValueError("v11 passage binding is missing or invalid")
        if not passage_ids:
            continue  # A document-level match cannot become writer evidence.
        if result["claim_id"] in old_ids:
            continue
        old_ids.add(result["claim_id"])
        accepted.append({**result, "source": source, "calibration_id": None,
                         "validation_scope": payload["validation_scope"],
                         "validation_run_id": payload.get("validation_run_id")})
    return accepted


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
            "source_type": "blog", "publication_date": source.get("date"),
            "chroma_ids": (item.get("passage_chroma_ids", source["chroma_ids"])
                           if automatic.get("version") in {"ontology-contract-auto.v3", "ontology-contract-auto.v4", "ontology-contract-auto.v5"}
                           else source["chroma_ids"]),
            "validation_origin": "automated", "calibration_id": item["calibration_id"],
            **({"source_author_status": source["author_status"]}
               if automatic.get("version") in {"ontology-contract-auto.v3", "ontology-contract-auto.v4", "ontology-contract-auto.v5"} else {}),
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
    admitted_ids = (set(mapping["admitted_chroma_ids"]) |
                    ({row_id for row in filtered for row_id in row["chroma_ids"]}
                     if automatic.get("version") in {"ontology-contract-auto.v3", "ontology-contract-auto.v4", "ontology-contract-auto.v5"} else
                     {row_id for item in claims for row_id in item["source"]["chroma_ids"]}))
    return {**mapping, "assertions": filtered,
            "admitted_chroma_ids": sorted(admitted_ids),
            "automatic_conflicts": sorted(excluded), "automatic_evidence_sha256": digest(automatic)}
