import hashlib
import json

import pytest

from tools.ontology_extraction_v11 import ExtractionV11, SpanClaimV11, _expand, _subwindows, run


class EmptyModel:
    calls = 0

    def verify_identity(self):
        pass

    def request(self, kind, _prompt, _payload, schema):
        assert kind == "extract" and schema is ExtractionV11
        self.calls += 1
        return ExtractionV11(claims=[]), {"request_id": "synthetic"}


def test_observation_span_is_exact_and_keeps_actual_subject():
    excerpt = "Acme grew revenue from existing customers.\nAnother sentence."
    proposal = SpanClaimV11(text="Acme grew revenue from existing customers.", subject="Acme",
                            speaker="Jason Lemkin", predicate="observes",
                            object="grew revenue from existing customers", supporting_spans=["s0"],
                            conditions=[], time=None, quantities=[])
    claim = _expand(proposal, excerpt)
    assert claim.quote == "Acme grew revenue from existing customers."
    assert claim.subject == "Acme"
    with pytest.raises(ValueError, match="Unknown supporting"):
        _expand(proposal.model_copy(update={"supporting_spans": ["missing"]}), excerpt)


def test_saturated_window_split_preserves_offsets():
    excerpt = "A" * 450 + "\n" + "B" * 450
    parts = _subwindows(100, excerpt)
    assert len(parts) == 2
    assert all(excerpt[left - 100:right - 100] == text for left, right, text in parts)
    assert parts[0][1] > parts[1][0]


def test_v11_empty_run_does_not_create_eligible_claims(tmp_path):
    body = "Acme grew revenue from existing customers."
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([{"source_id": "s1", "title": "Article", "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(), "split": "train",
        "chroma_ids": ["train_1"], "author_status": "human_admitted"}]))
    summary = run(catalog, tmp_path / "run", model=EmptyModel())
    assert summary["candidates"] == summary["runtime_eligible"] == 0
    assert summary["model_calls"] == 1


def test_v11_rejects_gold_questions_as_extraction_hint(tmp_path):
    body = "Acme grew revenue from existing customers."
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([{"source_id": "s1", "title": "Article", "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(), "split": "train",
        "chroma_ids": ["train_1"], "author_status": "human_admitted",
        "development_question_id": "dev_candidate_001"}]))
    questions = tmp_path / "gold.json"
    questions.write_text(json.dumps({"questions": [{"id": "gold_001", "topic": "Something"}]}))
    with pytest.raises(ValueError, match="24 development"):
        run(catalog, tmp_path / "run", questions_path=questions, model=EmptyModel())
