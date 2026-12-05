import json

import pytest

from backend.ontology_relevance import screen_relevance
from tests.test_ontology_retrieval_pool_v3 import _claim, _retriever


class Response:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_relevance_requires_exact_ids(monkeypatch):
    monkeypatch.setattr("backend.ontology_relevance.requests.post", lambda *args, **kwargs: Response({
        "done": True, "message": {"content": json.dumps({"items": [
            {"assertion_id": "other", "verdict": "relevant", "reason": "wrong id"}
        ]})},
    }))
    with pytest.raises(ValueError, match="omitted or invented"):
        screen_relevance("When to hire sales?", [_claim(1)], base_url="http://localhost:11434")


def test_relevance_receives_source_url_for_context(monkeypatch):
    captured = {}

    def fake_post(_url, **kwargs):
        captured.update(kwargs["json"])
        captured["timeout"] = kwargs["timeout"]
        return Response({"done": True, "message": {"content": json.dumps({"items": [
            {"assertion_id": "claim-1", "verdict": "irrelevant", "reason": "Different article topic"}
        ]})}})

    monkeypatch.setattr("backend.ontology_relevance.requests.post", fake_post)
    result = screen_relevance("Win back churned customers", [_claim(1)], base_url="http://localhost:11434")
    assert result["claim-1"]["verdict"] == "irrelevant"
    assert captured["timeout"] == 240
    assert json.loads(captured["messages"][1]["content"])["claims"][0]["source_url"] == "https://example.test/1"


def test_irrelevant_claims_do_not_reach_writer_pool(monkeypatch):
    retriever, _ = _retriever(monkeypatch, [
        {"id": "train_1", "text": "Supported quote 1 is here."}
    ], [_claim(1)])
    result = retriever.retrieve(
        [0.0] * 768, topic="Should the founder share the CEO role?",
        relevance_checker=lambda topic, claims: {
            "claim-1": {"verdict": "irrelevant", "reason": "The claim is about an investor pitch."}
        },
    )
    assert result["status"] == "insufficient_evidence"
    assert result["claims"] == []
    assert result["sources"] == []
    assert result["exclusions"][-1]["reason"] == "topic_irrelevant"


def test_relevance_checker_unavailable_fails_closed(monkeypatch):
    retriever, _ = _retriever(monkeypatch, [
        {"id": "train_1", "text": "Supported quote 1 is here."}
    ], [_claim(1)])
    with pytest.raises(Exception, match="relevance check failed"):
        retriever.retrieve([0.0] * 768, topic="Should the founder share the CEO role?",
                           relevance_checker=lambda *args: 1 / 0)
