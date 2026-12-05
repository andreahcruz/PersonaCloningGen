"""Synthetic calibration fixtures verify the gate, not real model quality."""
import hashlib
from copy import deepcopy

import pytest

from research.ontology_publication import validate_automatic_evidence, expand_mapping
from research.ontology_validation import Settings, VERIFY_PROMPT, DIMENSIONS, VERSION, calibration_report, digest, active_dimensions, programmatic_checks
from research.ontology_validation_v9 import VERSION as V9_VERSION, programmatic_checks_v9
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


def contract_payload():
    document = source()
    document["url"] = "https://example.test/source"
    claim = proposal()
    verdict = {name: "supported" if name in active_dimensions(claim) else "not_applicable" for name in DIMENSIONS}
    result = {
        "decision": "automatic_pass_candidate", "validation_origin": "automated",
        "source_id": document["source_id"], "source_sha256": document["body_sha256"],
        "claim": claim.model_dump(), "claim_id": digest({"source": document["source_id"],
                                                        "body": document["body_sha256"], "claim": claim.model_dump()}),
        "programmatic": programmatic_checks(document, claim),
        "verification": {"model_digest": Settings().verifier_digest},
        "semantic": {**verdict, "missing_qualifications": []},
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
    }
    return {"version": "ontology-contract-auto.v1", "validation_scope":
            "automatic_contract_checks_not_human_approved", "validation_run_id": "synthetic",
            "validator_version": VERSION, "verifier_prompt_sha256": result["verifier_prompt_sha256"],
            "sources": [document], "results": [result]}


def test_contract_auto_policy_keeps_provenance_and_no_human_approval():
    value = contract_payload()
    claims = validate_automatic_evidence(value)
    assert len(claims) == 1
    assert claims[0]["validation_scope"] == "automatic_contract_checks_not_human_approved"
    assert "reviewer" not in claims[0]
    mapping = expand_mapping({"assertions": [], "admitted_chroma_ids": []}, value)
    assert mapping["assertions"][0]["validation_origin"] == "automated"


def test_contract_v2_keeps_historical_human_veto_without_requiring_new_approvals():
    value = contract_payload()
    value["version"] = "ontology-contract-auto.v2"
    value["review_vetoes"] = [{"claim_id": f"historical-{i}", "human_label": "reject",
                                "reviewer": "Andrea", "review_reference": "recorded review"} for i in range(4)]
    assert len(validate_automatic_evidence(value)) == 1
    value["review_vetoes"][0]["claim_id"] = value["results"][0]["claim_id"]
    with pytest.raises(ValueError, match="Previously rejected"):
        validate_automatic_evidence(value)


def test_contract_v3_revalidates_new_automatic_claims_and_preserves_v8():
    legacy = contract_payload()
    legacy["version"] = "ontology-contract-auto.v2"
    legacy["review_vetoes"] = [{"claim_id": f"historical-{i}", "human_label": "reject",
                                "reviewer": "Andrea", "review_reference": "recorded review"} for i in range(4)]
    document = source("Add value in the first interaction.")
    document.update({"source_id": "new-source", "url": "https://example.test/new",
                     "group_id": "new-group", "author_status": "dataset_attributed_unverified"})
    claim = proposal(text="Jason Lemkin recommends adding value in the first interaction.",
                     predicate="recommends", object="adding value in the first interaction",
                     quote=document["body"], conditions=[])
    verdict = {name: "supported" if name in active_dimensions(claim) else "not_applicable" for name in DIMENSIONS}
    result = {"version": V9_VERSION, "decision": "automatic_pass_candidate", "validation_origin": "automated",
              "source_id": document["source_id"], "source_sha256": document["body_sha256"],
              "claim": claim.model_dump(), "claim_id": digest({"source": document["source_id"],
                  "body": document["body_sha256"], "claim": claim.model_dump()}),
              "programmatic": programmatic_checks_v9(document, claim),
              "passage_chroma_ids": ["train_1"],
              "verification": {"model_digest": Settings().verifier_digest},
              "semantic": {**verdict, "missing_qualifications": []},
              "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()}
    value = {"version": "ontology-contract-auto.v3",
             "validation_scope": "automatic_contract_checks_not_human_approved",
             "validation_run_id": "synthetic-v9", "validator_version": V9_VERSION,
             "verifier_prompt_sha256": result["verifier_prompt_sha256"],
             "legacy_evidence": legacy, "sources": [document], "results": [result]}
    assert len(validate_automatic_evidence(value)) == 2
    mapped = expand_mapping({"assertions": [], "admitted_chroma_ids": []}, value)
    assert len(mapped["assertions"]) == 2
    assert any(row.get("source_author_status") == "dataset_attributed_unverified"
               for row in mapped["assertions"])
    changed = deepcopy(value)
    changed["results"][0]["claim"]["text"] += " Always."
    with pytest.raises(ValueError, match="exact-evidence|provenance"):
        validate_automatic_evidence(changed)


@pytest.mark.parametrize("tamper", ["body", "claim", "programmatic", "semantic", "decision", "source", "model"])
def test_contract_auto_fails_closed_on_changed_evidence(tamper):
    value = contract_payload()
    row = value["results"][0]
    if tamper == "body":
        value["sources"][0]["body"] += " More text."
    elif tamper == "claim":
        row["claim"]["text"] += " Always."
    elif tamper == "programmatic":
        row["programmatic"]["start"] += 1
    elif tamper == "semantic":
        row["semantic"]["conditions"] = "contradicted"
    elif tamper == "decision":
        row["decision"] = "review_required"
    elif tamper == "source":
        value["sources"][0]["author_status"] = "pending"
    elif tamper == "model":
        row["verification"] = None
    if tamper == "decision":
        assert validate_automatic_evidence(value) == []
    else:
        with pytest.raises(ValueError):
            validate_automatic_evidence(value)


def test_contract_release_round_trip_preserves_prior_human_bundle(tmp_path):
    from pathlib import Path
    import json
    import duckdb
    from tools.build_contract_ontology_release import build
    from backend.ontology import OntologyRetriever, OntologyUnavailable

    root = Path(__file__).resolve().parents[1]
    source_release = root / "artifacts/ontology-human-local-20261129"
    screening = root / "experiments/EXP-20261129-009-ontology-v8-rescreen"
    review = root / "artifacts/ontology-v7-independent-calibration-review"
    if not (source_release / "release-contract.json").exists() or not (screening / "manifest.json").exists():
        pytest.skip("Local pilot artifacts are not distributed with this checkout")
    output = tmp_path / "new-release"
    release = build(source_release, screening, review, output)
    assert release["evidence_policy"] == "human_reviewed_v1_plus_automatic_checked_v2"
    assert release["automatically_checked_claims"] == 4
    assert (output / "published-snapshot.json").read_bytes() == (source_release / "published-snapshot.json").read_bytes()
    retriever = OntologyRetriever({"ONTOLOGY_RAG_ENABLED": "true",
                                   "ONTOLOGY_DB_PATH": str(output / "published-evidence.duckdb"),
                                   "ONTOLOGY_MAPPING_PATH": str(output / "chroma-v2-mapping.json"),
                                   "ONTOLOGY_RELEASE_PATH": str(output / "release-contract.json")})
    bundle, archive, _ = retriever._load_bundle()
    mapping = retriever._load_mapping(bundle, archive["eligible"])
    assert len(mapping["assertions"]) == 5
    assert sum(row.get("validation_origin") == "automated" for row in mapping["assertions"]) == 4
    with pytest.raises(ValueError, match="overwrite"):
        build(source_release, screening, review, output)

    # Even if a release checksum were updated, a divergent DB archive cannot
    # masquerade as the authoritative JSON evidence.
    db = duckdb.connect(str(output / "published-evidence.duckdb"))
    db.execute("UPDATE automatic_evidence_archive SET payload_json='{}' WHERE id=1")
    db.close()
    contract = json.loads((output / "release-contract.json").read_text())
    from tools.verify_ontology_release import sha256
    contract["files"]["published-evidence.duckdb"] = sha256(output / "published-evidence.duckdb")
    (output / "release-contract.json").write_text(json.dumps(contract))
    with pytest.raises(OntologyUnavailable, match="parity"):
        retriever._load_mapping(bundle, archive["eligible"])


def test_typed_ontology_constraints_do_not_guess_missing_scope():
    from backend.ontology import _constraint_reasons
    candidate = {"structured_claim": {"subject": "Jason Lemkin", "speaker": "Jason Lemkin",
                                      "object": "choosing a CRM", "predicate": "recommends",
                                      "conditions": ["when hiring a VP of Sales"], "time": None}}
    assert _constraint_reasons(candidate, {"entity": "Jason Lemkin", "predicate": "recommends",
                                           "condition": "when hiring a VP of Sales"}) == []
    assert _constraint_reasons(candidate, {"time": "2025"}) == ["time_constraint_mismatch"]
    assert _constraint_reasons(candidate, {"condition": "when hiring"}) == ["condition_constraint_mismatch"]
    assert _constraint_reasons({"claim": "No structured fields"}, {"entity": "Jason Lemkin"}) == [
        "unstructured_claim_cannot_satisfy_constraints"]


def test_v2_row_binding_rejects_v1_or_wrong_source_group():
    from backend.ontology import OntologyRetriever, OntologyUnavailable

    class Collection:
        def __init__(self, metadata):
            self.metadata = metadata

        def get(self, *, ids, include):
            return {"ids": ids, "metadatas": [self.metadata]}

    mapping = {"row_bindings": {"train_718": {"group_id": "frozen-group", "split": "train"}}}
    OntologyRetriever._verify_mapped_rows(Collection({"split": "train", "group_id": "frozen-group",
                                                      "row_id": 718}), mapping)
    with pytest.raises(OntologyUnavailable, match="source group"):
        OntologyRetriever._verify_mapped_rows(Collection({"split": "train", "group_id": "v1-other-group",
                                                          "row_id": 718}), mapping)
    with pytest.raises(OntologyUnavailable, match="source group"):
        OntologyRetriever._verify_mapped_rows(Collection({"split": "test", "group_id": "frozen-group",
                                                          "row_id": 718}), mapping)
