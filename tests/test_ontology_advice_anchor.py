from research.ontology_advice_anchor import has_advice_anchor, publication_screen_reason, screen_pass_candidates
from research.ontology_validation import Proposal


def _claim(text: str, quote: str, predicate: str = "recommends") -> Proposal:
    return Proposal.model_validate({
        "text": f"Jason Lemkin {predicate} {text}.", "subject": "Jason Lemkin",
        "speaker": "Jason Lemkin", "predicate": predicate, "object": text,
        "quote": quote, "conditions": [], "time": None, "quantities": [],
    })


def test_explicit_advice_with_matching_action_passes():
    assert has_advice_anchor(_claim("segmenting pricing", "Segment your pricing. It is OK."))
    assert has_advice_anchor(_claim("demoing upcoming features", "One great way is to demo upcoming features."))
    assert has_advice_anchor(_claim("selling just because you are tired", "But don't sell just because you're tired.", "discourages"))


def test_observation_is_not_turned_into_advice_by_unrelated_imperative():
    assert not has_advice_anchor(_claim(
        "knowing the market cold", "The best founders know the market cold. Ask for tough feedback."))
    assert not has_advice_anchor(_claim(
        "a VP of Sales not hitting marks", "If a VP of Sales does not hit these marks, it is a sign they are not the right fit.",
        "discourages"))


def test_unsupported_purpose_is_withheld_even_when_action_is_explicit():
    claim = _claim("demoing upcoming features to add value to a customer account",
                   "One great way is to demo upcoming features. I would love to help even more.")
    assert has_advice_anchor(claim)
    assert publication_screen_reason(claim) == "purpose_not_verbatim_in_support_quote"


def test_screen_records_exact_candidate_ids_without_mutating_decisions():
    claim = _claim("knowing the market cold", "The best founders know the market cold. Ask for feedback.")
    rows = [{"claim_id": "c1", "claim": claim.model_dump(), "decision": "automatic_pass_candidate",
             "passage_chroma_ids": ["train_1"]}]
    assert screen_pass_candidates(rows) == {"c1": "advice_action_not_anchored_to_prescriptive_clause"}
    assert rows[0]["decision"] == "automatic_pass_candidate"
