from copy import deepcopy
import hashlib

import pytest

import research.ontology_publication as publication
from research.ontology_validation import DIMENSIONS, Settings, VERIFY_PROMPT, active_dimensions, digest
from research.ontology_validation_v11 import ProposalV11, VERSION, programmatic_checks_v11


def payload():
    body = "Acme grew revenue from existing customers."
    source = {"source_id": "source-1", "url": "https://example.test/acme",
              "body": body, "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
              "split": "train", "chroma_ids": ["train_1"], "group_id": "group-1",
              "author_status": "human_admitted"}
    claim = ProposalV11(text=body, subject="Acme", speaker="Jason Lemkin", predicate="observes",
                        object="grew revenue from existing customers", quote=body,
                        conditions=[], time=None, quantities=[])
    verdict = {name: "supported" if name in active_dimensions(claim) else "not_applicable"
               for name in DIMENSIONS}
    result = {"version": VERSION, "decision": "automatic_pass_candidate", "validation_origin": "automated",
              "source_id": source["source_id"], "source_sha256": source["body_sha256"],
              "claim": claim.model_dump(), "claim_id": digest({"source": source["source_id"],
                  "body": source["body_sha256"], "claim": claim.model_dump()}),
              "programmatic": programmatic_checks_v11(source, claim), "passage_chroma_ids": ["train_1"],
              "verification": {"model_digest": Settings().verifier_digest},
              "semantic": {**verdict, "missing_qualifications": []},
              "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest()}
    return {"version": "ontology-contract-auto.v5",
            "validation_scope": "automatic_contract_checks_not_human_approved",
            "validator_version": VERSION, "verifier_prompt_sha256": result["verifier_prompt_sha256"],
            "previous_evidence": {"version": "ontology-contract-auto.v4",
                                  "legacy_evidence": {"review_vetoes": [], "results": []}},
            "sources": [source], "results": [result], "validation_run_id": "synthetic-v11"}


def test_v11_observation_is_distinct_from_human_approval(monkeypatch):
    monkeypatch.setattr(publication, "validate_screened_automatic_evidence", lambda _previous: [])
    value = payload()
    claims = publication.validate_automatic_evidence(value)
    assert len(claims) == 1
    assert claims[0]["claim"]["predicate"] == "observes"
    assert claims[0]["validation_scope"] == "automatic_contract_checks_not_human_approved"
    assert "reviewer" not in claims[0]
    mapped = publication.expand_mapping({"assertions": [], "admitted_chroma_ids": []}, value)
    assert mapped["assertions"][0]["chroma_ids"] == ["train_1"]


@pytest.mark.parametrize("tamper", ["claim", "speaker", "passage", "verifier", "status"])
def test_v11_fails_closed_on_changed_evidence(monkeypatch, tamper):
    monkeypatch.setattr(publication, "validate_screened_automatic_evidence", lambda _previous: [])
    value = deepcopy(payload())
    row = value["results"][0]
    if tamper == "claim":
        row["claim"]["text"] += " Always."
    elif tamper == "speaker":
        row["claim"]["speaker"] = "A customer"
    elif tamper == "passage":
        row["passage_chroma_ids"] = ["train_999"]
    elif tamper == "verifier":
        row["verification"]["model_digest"] = "other"
    else:
        value["sources"][0]["author_status"] = "pending"
    with pytest.raises(ValueError):
        publication.validate_automatic_evidence(value)


def test_document_level_observation_is_not_writer_evidence(monkeypatch):
    monkeypatch.setattr(publication, "validate_screened_automatic_evidence", lambda _previous: [])
    value = payload()
    value["results"][0]["passage_chroma_ids"] = []
    assert publication.validate_automatic_evidence(value) == []
