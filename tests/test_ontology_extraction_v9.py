import hashlib
import json

import pytest

from research.ontology_validation import Proposal, programmatic_checks
from research.ontology_validation_v9 import programmatic_checks_v9
from tools.ontology_extraction_v9 import TypedExtraction, _candidate_issue, run


def _source(body="Add value in the first interaction."):
    return {"source_id": "source:1", "title": "Test article", "body": body,
            "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "author_status": "human_admitted", "split": "train", "chroma_ids": ["train_1"]}


def test_metric_schema_uses_actual_subject_not_author():
    parsed = TypedExtraction.model_validate({"claims": [{
        "text": "Acme had $2 million ARR in 2024.", "subject": "Acme", "speaker": "Jason Lemkin",
        "predicate": "has_metric", "object": "annual recurring revenue",
        "supporting_spans": ["s0"], "conditions": [], "time": "2024",
        "quantities": [{"surface": "$2 million", "subject": "Acme", "metric": "ARR", "period": "2024"}],
    }]})
    assert parsed.claims[0].subject == "Acme"
    malformed = TypedExtraction.model_validate({"claims": [{**parsed.claims[0].model_dump(), "quantities": []}]})
    assert _candidate_issue(malformed.claims[0]) == "metric_without_bound_quantity"


def test_v9_imperative_does_not_change_v8_or_erase_other_failures():
    source = _source()
    claim = Proposal(text="Jason Lemkin recommends adding value in the first interaction.",
                     subject="Jason Lemkin", speaker="Jason Lemkin", predicate="recommends",
                     object="adding value in the first interaction", quote=source["body"],
                     conditions=[], time=None, quantities=[])
    assert "observation_not_explicit_author_advice" in programmatic_checks(source, claim)["issues"]
    assert programmatic_checks_v9(source, claim)["passed"]
    unsupported = claim.model_copy(update={"text": "Jason Lemkin recommends adding 100% value in the first interaction."})
    assert "claim_number_absent_from_quote" in programmatic_checks_v9(source, unsupported)["issues"]


class EmptyModel:
    calls = 0

    def verify_identity(self):
        pass

    def request(self, kind, _prompt, _payload, schema):
        assert kind == "extract" and schema is TypedExtraction
        self.calls += 1
        return TypedExtraction(claims=[]), {"request_id": "fake"}


def test_run_records_empty_candidate_result_without_publishing(tmp_path):
    catalog = tmp_path / "sources.json"
    catalog.write_text(json.dumps([_source()]))
    out = tmp_path / "experiment"
    result = run(catalog, out, model=EmptyModel())
    assert result["sources"] == 1
    assert result["candidates"] == result["runtime_eligible"] == 0
    assert result["model_calls"] == 1
    assert json.loads((out / "raw" / "failures.json").read_text()) == []
    with pytest.raises(ValueError, match="overwrite"):
        run(catalog, out, model=EmptyModel())


def test_run_rejects_mutated_frozen_body(tmp_path):
    source = _source()
    source["body"] = "mutated"
    catalog = tmp_path / "sources.json"
    catalog.write_text(json.dumps([source]))
    with pytest.raises(ValueError, match="frozen body changed"):
        run(catalog, tmp_path / "experiment", model=EmptyModel())
