from __future__ import annotations

import json

from backend import ontology_screen


CLAIMS = [{"claim": "Jason Lemkin discourages raising prices as a growth strategy."}]


def run(draft: str, monkeypatch):
    return ontology_screen.screen_draft(
        draft, CLAIMS, completion_status="pass", format_status="pass",
        finish_reason="stop", base_url="http://ollama.test", model="llama3.1:8b",
        timeout_seconds=10,
    )


def test_known_unsupported_pricing_draft_is_withheld(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "verdict": "unsupported",
                "unsupported_assertions": ["A price increase means the founder ran out of ideas.",
                                            "Price increases will backfire."],
                "reason": "The eligible claim only discourages using price increases as a growth strategy.",
            })}}

    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: Response())
    result = run("Raising prices means you ran out of ideas. It will backfire.", monkeypatch)
    assert result["verdict"] in {"unsupported", "uncertain"}
    assert result["unsupported_assertions"]


def test_known_pricing_explanation_fails_without_judge(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("verifier called")))
    result = run("Raising prices means you ran out of ideas. Price increases will backfire.", monkeypatch)
    assert result["reason"] == "unbound_causal_or_generalized_expansion"


def test_generalized_vp_sales_claim_is_withheld_without_judge(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("verifier called")))
    claims = [{"claim": "Jason Lemkin recommends letting your VP of Sales pick their CRM."}]
    result = ontology_screen.screen_draft(
        "The best VPs of Sales know how to use all the tools at their disposal. "
        "Let them pick their CRM.", claims, completion_status="pass", format_status="pass",
        finish_reason="stop", base_url="http://ollama.test", model="llama3.1:8b",
        timeout_seconds=10,
    )
    assert result["verdict"] == "uncertain"
    assert "The best VPs" in result["unsupported_assertions"][0]


def test_new_number_fails_without_verifier_call(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("verifier called")))
    result = run("Revenue will rise 25% if you raise prices.", monkeypatch)
    assert result["reason"] == "numbers_absent_from_eligible_claims"


def test_thread_numbering_is_not_a_factual_claim():
    assert ontology_screen._numbers("1/ Do not use pricing as a growth strategy.\n2/ Talk to customers.") == set()


def test_incomplete_or_bad_format_fails_without_verifier(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("verifier called")))
    result = ontology_screen.screen_draft(
        "Unfinished", CLAIMS, completion_status="pass", format_status="fail",
        finish_reason="length", base_url="http://ollama.test", model="llama3.1:8b",
        timeout_seconds=10,
    )
    assert result["verdict"] == "uncertain"
    assert result["reason"] == "incomplete_or_format_failure"


def test_invalid_verifier_response_fails_closed(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"done_reason": "stop", "message": {"content": "not json"}}

    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: Response())
    assert run("Do not use price increases as your growth strategy.", monkeypatch)["verdict"] == "uncertain"
