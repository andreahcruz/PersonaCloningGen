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


def test_relevance_screen_receives_the_original_topic(monkeypatch):
    requests_seen = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "verdict": "uncertain", "unsupported_assertions": [],
                "reason": "The pricing claim does not answer the customer-handoff topic.",
            })}}

    def fake_post(_url, **kwargs):
        requests_seen.append(kwargs["json"])
        return Response()

    monkeypatch.setattr(ontology_screen.requests, "post", fake_post)
    result = ontology_screen.screen_draft(
        "Do not use pricing as a growth strategy.", CLAIMS,
        completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
        topic="How should a team hand off a customer account?",
    )
    assert result["verdict"] == "uncertain"
    assert json.loads(requests_seen[0]["messages"][1]["content"])["topic"] == "How should a team hand off a customer account?"


def test_exact_claim_only_draft_uses_separate_topic_check(monkeypatch):
    claims = [
        {"claim": "Jason Lemkin recommends inviting churned customers to new product releases and webinars."},
        {"claim": "Jason Lemkin discourages letting SDRs or AEs turn reactivation efforts into spam."},
    ]
    seen = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "verdict": "relevant", "reason": "Both claims concern reactivating churned customers.",
            })}}

    def fake_post(_url, **kwargs):
        seen.append(kwargs["json"])
        return Response()

    monkeypatch.setattr(ontology_screen.requests, "post", fake_post)
    result = ontology_screen.screen_draft(
        "  ".join(claim["claim"] for claim in claims), claims,
        completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
        topic="How should we win back customers who left?",
    )
    assert result["verdict"] == "supported"
    assert result["reason"] == "exact_eligible_claims_and_topic_relevant"
    assert seen[0]["messages"][0]["content"] == ontology_screen.TOPIC_PROMPT


def test_exact_supported_winback_claims_do_not_depend_on_faulty_judge(monkeypatch):
    claims = [
        {"claim": "Jason Lemkin recommends inviting churned customers to new product releases and webinars.",
         "support_quote": "Invite customers to all new product releases and webinars."},
        {"claim": "Jason Lemkin discourages letting SDRs or AEs turn reactivation efforts into spam.",
         "support_quote": "They can win back your business. Just don't let them turn it into spam."},
    ]
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("An exact claim-only draft should not need a factuality model call")))
    result = ontology_screen.screen_draft(
        "  ".join(item["claim"] for item in claims), claims,
        completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
        topic="How should we win back customers who left?",
    )
    assert result["verdict"] == "supported"
    assert result["reason"] == "exact_eligible_claims_with_two_direct_topic_terms"


def test_recorded_third_person_claim_echo_is_withheld_for_author_voice(monkeypatch):
    claims = [
        {"claim": "Jason Lemkin recommends inviting churned customers to new product releases and webinars."},
        {"claim": "Jason Lemkin discourages letting SDRs or AEs turn reactivation efforts into spam."},
    ]
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("A third-person draft should be withheld before the verifier runs")))
    draft = " ".join(item["claim"] for item in claims)
    result = ontology_screen.screen_draft(
        draft, claims, completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
        topic="How should we win back customers who left?", require_author_voice=True,
    )
    assert result["verdict"] == "uncertain"
    assert result["reason"] == "third_person_persona_voice"


def test_exact_first_person_rendering_passes_without_faulty_judge(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("Exact first-person claim wording should not need the factuality model")))
    claims = [
        {"claim": "Jason Lemkin recommends inviting churned customers to new product releases and webinars.",
         "support_quote": "Invite churned customers to new product releases and webinars to win them back."},
        {"claim": "Jason Lemkin discourages letting SDRs or AEs turn reactivation efforts into spam.",
         "support_quote": "Do not let SDRs or AEs turn win-back efforts into spam."},
    ]
    result = ontology_screen.screen_draft(
        "I recommend inviting churned customers to new product releases and webinars. "
        "I discourage letting SDRs or AEs turn reactivation efforts into spam.", claims,
        completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
        topic="How should we win back customers who left?", require_author_voice=True,
    )
    assert result["verdict"] == "supported"
    assert result["reason"] == "exact_eligible_claims_with_two_direct_topic_terms"


def test_first_person_shortcut_does_not_impersonate_a_third_party():
    claim = {"claim": "Jason Lemkin recommends inviting churned customers to webinars.",
             "structured_claim": {"speaker": "Another author"}}
    assert not ontology_screen._exact_claim_sentences(
        "I recommend inviting churned customers to webinars.", [claim])
    assert not ontology_screen._exact_claim_sentences(
        "I recommend inviting churned customers to webinars and doubling revenue.",
        [{"claim": "Jason Lemkin recommends inviting churned customers to webinars."}])


def test_one_generic_topic_word_is_not_enough_for_exact_claim_shortcut():
    claim = {"claim": "Jason Lemkin recommends inviting churned customers to webinars.",
             "support_quote": "Invite churned customers to webinars."}
    assert not ontology_screen._has_direct_topic_words(
        "How should I transfer a customer account to a new owner?", [claim])


def test_exact_claims_are_not_enough_for_an_unrelated_topic(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"done_reason": "stop", "message": {"content": json.dumps({
                "verdict": "irrelevant", "reason": "The claim is about pricing, not pet insurance.",
            })}}

    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: Response())
    result = ontology_screen.screen_draft(
        CLAIMS[0]["claim"], CLAIMS, completion_status="pass", format_status="pass",
        finish_reason="stop", base_url="http://ollama.test", model="llama3.1:8b",
        timeout_seconds=10, topic="How should I choose pet insurance?",
    )
    assert result["verdict"] == "uncertain"
    assert "topic_not_established" in result["reason"]


def test_added_sentence_cannot_use_exact_claim_shortcut():
    assert not ontology_screen._exact_claim_sentences(
        CLAIMS[0]["claim"] + " This always doubles revenue.", CLAIMS)


def test_immediately_preceding_exact_jason_claim_can_bind_he():
    claims = [
        {"claim": "Jason Lemkin recommends inviting churned customers to webinars."},
        {"claim": "Jason Lemkin discourages turning reactivation into spam."},
    ]
    draft = ("Jason Lemkin recommends inviting churned customers to webinars. "
             "He discourages turning reactivation into spam.")
    assert ontology_screen._exact_claim_sentences(draft, claims)
    assert not ontology_screen._exact_claim_sentences(
        "He discourages turning reactivation into spam.", claims)
    assert not ontology_screen._exact_claim_sentences(
        draft + " He guarantees it will double revenue.", claims)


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


def test_recorded_account_handoff_draft_is_withheld_without_judge(monkeypatch):
    monkeypatch.setattr(ontology_screen.requests, "post", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("verifier called")))
    claims = [{"claim": "Jason Lemkin recommends demoing upcoming features/an upcoming release to add value to a customer account."}]
    draft = ("Jason Lemkin recommends demoing upcoming features/an upcoming release to add value to a customer account. "
             "He suggests that this can be done in a way that is not too intrusive or time-consuming for the customer. "
             "This approach can help to increase customer satisfaction and retention.")
    result = ontology_screen.screen_draft(
        draft, claims, completion_status="pass", format_status="pass", finish_reason="stop",
        base_url="http://ollama.test", model="llama3.1:8b", timeout_seconds=10,
    )
    assert result["verdict"] == "uncertain"
    assert result["reason"] == "unbound_concrete_detail_expansion"
    assert len(result["unsupported_assertions"]) == 2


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
