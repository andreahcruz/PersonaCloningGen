"""Synthetic calibration fixtures verify the gate, not real model quality."""
import hashlib
from copy import deepcopy

import pytest

from research.ontology_publication import validate_automatic_evidence, expand_mapping
from research.ontology_validation import Settings, VERIFY_PROMPT, DIMENSIONS, calibration_report, digest, active_dimensions
from test_ontology_automation import source, proposal


def payload():
    cases=[{"case_id":str(i),"source_id":str(i%3),"human_label":"accept" if i<5 else "reject",
            "reviewer":"synthetic test reviewer","review_reference":"fixture only"} for i in range(13)]
    results=[{"case_id":str(i),"decision":"automatic_pass_candidate" if i<5 else "automatic_reject"} for i in range(13)]
    document=source()
    claim=proposal()
    verdict={name:"supported" if name in active_dimensions(claim) else "not_applicable" for name in DIMENSIONS}
    result={"decision":"automatic_pass_candidate","validation_origin":"automated", "source_id":document['source_id'],
            "source_sha256":document['body_sha256'],"claim":claim.model_dump(),
            "claim_id":digest({"source":document['source_id'],"body":document['body_sha256'],"claim":claim.model_dump()}),
            "verification":{"model_digest":Settings().verifier_digest},
            "semantic":{**verdict,"missing_qualifications":[]},
            "verifier_prompt_sha256":hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()}
    return {"version":"ontology-automatic-evidence.v1","sources":[document],"results":[result],
            "calibration_cases":cases,"calibration_results":results,"calibration_report":calibration_report(cases,results),
            "verifier_prompt_sha256":hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()}


def test_recomputed_gate_allows_a_distinct_machine_record():
    value=payload()
    approved=validate_automatic_evidence(value)
    assert len(approved)==1
    assert approved[0]['validation_origin']=='automated'
    assert 'reviewer' not in approved[0]


def test_forged_pass_boolean_is_insufficient():
    value=payload()
    value['calibration_results'][5]['decision']='automatic_pass_candidate'
    with pytest.raises(ValueError,match='calibration'):
        validate_automatic_evidence(value)


def test_missing_negative_outcome_cannot_count_as_correct_rejection():
    value=payload()
    value['calibration_results'].pop()
    with pytest.raises(ValueError,match='missing outcomes'):
        validate_automatic_evidence(value)


def test_changed_claim_cannot_keep_prior_validation():
    value=payload()
    value['results'][0]['claim']['text']='Jason Lemkin recommends raising prices for every purpose.'
    with pytest.raises(ValueError):validate_automatic_evidence(value)


@pytest.mark.parametrize('label', ['reject', 'unsure'])
@pytest.mark.parametrize('legacy_id', [False, True])
def test_global_gate_cannot_override_explicit_human_veto(label, legacy_id):
    value = payload()
    claim = value['results'][0]
    value['calibration_cases'].append({
        'case_id': 'legacy:review-record' if legacy_id else claim['claim_id'], 'source_id': claim['source_id'],
        'source_sha256': claim['source_sha256'], 'claim': claim['claim'],
        'human_label': label, 'reviewer': 'synthetic reviewer',
        'review_reference': 'explicit fixture veto',
    })
    value['calibration_results'].append({
        'case_id': 'legacy:review-record' if legacy_id else claim['claim_id'], 'decision': 'review_required',
    })
    value['calibration_report'] = calibration_report(value['calibration_cases'], value['calibration_results'])
    assert value['calibration_report']['passed']
    assert validate_automatic_evidence(value) == []


def test_duplicate_human_labels_cannot_be_resolved_by_last_wins():
    value = payload()
    value['calibration_cases'].append({**value['calibration_cases'][0], 'human_label': 'reject'})
    with pytest.raises(ValueError, match='Duplicate calibration'):
        validate_automatic_evidence(value)


def test_development_release_keeps_machine_claims_separate_from_human_approval():
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1]
    release = root / "artifacts/ontology-development-release-v8-20261129"
    if not (release / "automatic-evidence.json").exists():
        pytest.skip("Local development release artifact is not included in the code repository")
    evidence = json.loads((release / "automatic-evidence.json").read_text())
    mapping = json.loads((release / "chroma-v2-mapping.json").read_text())
    claims = validate_automatic_evidence(evidence)
    assert len(claims) == 4
    assert all(item["validation_scope"] == "post_hoc_development_screening_not_independent" for item in claims)
    assert sum(row.get("validation_origin") == "automated" for row in mapping["assertions"]) == 4
    assert sum(row.get("validation_origin") != "automated" for row in mapping["assertions"]) == 1
    assert all(row["validation_scope"] == evidence["validation_scope"]
               for row in mapping["assertions"] if row.get("validation_origin") == "automated")


def test_development_evidence_rejects_forged_scope_and_changed_claim():
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1]
    if not (root / "artifacts/ontology-development-release-v8-20261129/automatic-evidence.json").exists():
        pytest.skip("Local development release artifact is not included in the code repository")
    evidence = json.loads((root / "artifacts/ontology-development-release-v8-20261129/automatic-evidence.json").read_text())
    forged = deepcopy(evidence)
    forged["validation_scope"] = "independently_calibrated"
    with pytest.raises(ValueError, match="non-independent"):
        validate_automatic_evidence(forged)
    changed = deepcopy(evidence)
    next(row for row in changed["results"] if row["decision"] == "automatic_pass_candidate")["claim"]["text"] += " Always."
    with pytest.raises(ValueError, match="claim identity"):
        validate_automatic_evidence(changed)
    veto = deepcopy(evidence)
    case = next(row for row in veto["review_cases"] if row["human_label"] == "reject")
    next(row for row in veto["results"] if row["claim_id"] == case["claim_id"])["decision"] = "automatic_pass_candidate"
    with pytest.raises(ValueError, match="recorded human decisions"):
        validate_automatic_evidence(veto)
