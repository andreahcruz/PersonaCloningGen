from pathlib import Path
import hashlib
import json

import pytest
from pydantic import ValidationError

from research.ontology_validation import (
    DIMENSIONS, Proposal, RecordedModel, Settings, Verdict,
    calibration_report, programmatic_checks, verify_claim, windows,
)


def source(body="If growth slows, raising prices alone is not a growth strategy."):
    return {"source_id": "test-source", "body": body, "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "split": "train", "chroma_ids": ["train_1"], "author_status": "human_admitted"}


def proposal(**changes):
    base = dict(text="Lemkin discourages relying on price increases for growth when growth slows.", subject="Jason Lemkin",
                speaker="Jason Lemkin", predicate="discourages", object="price increases as a growth strategy",
                quote=source()["body"], conditions=["If growth slows"], time=None, quantities=[], legacy_structure=None)
    return Proposal(**{**base, **changes})


def test_exact_unicode_quote_and_absolute_offsets():
    document = source("🙂 Intro. " + source()["body"])
    checks = programmatic_checks(document, proposal())
    assert checks["passed"]
    assert document["body"][checks["start"]:checks["end"]] == proposal().quote


def test_v7_reviewed_false_passes_are_demoted_without_losing_accepted_cases():
    root = Path(__file__).resolve().parents[1]
    if not (root / "artifacts/ontology-v7-independent-calibration-review/cases.json").exists():
        pytest.skip("Local calibration artifacts are not included in the code repository")
    packet = json.loads((root / "artifacts/ontology-v7-independent-calibration-review/cases.json").read_text())["cases"]
    decisions = json.loads((root / "artifacts/ontology-v7-independent-calibration-review/andrea-decisions-20261129.json").read_text())["decisions"]
    sources = {row["source_id"]: row for row in json.loads((root / "experiments/EXP-20261129-002-ontology-v7-rescreen/sources.json").read_text())}
    assert len(packet) == 8
    for case in packet:
        passed = programmatic_checks(sources[case["source_id"]], Proposal.model_validate(case["claim"]))["passed"]
        assert passed == (decisions[case["case_id"]] == "accept"), case["case_id"]


@pytest.mark.parametrize("change,issue", [
    ({"conditions": []}, "possible_missing_condition"),
    ({"text": "Lemkin says revenue grows by 80%."}, "claim_number_absent_from_quote"),
    ({"quote": "Invented supporting text"}, "missing_or_ambiguous_exact_quote"),
    ({"speaker": "Other founder"}, "ambiguous_or_third_party_speaker"),
])
def test_programmatic_checks_flag_unsafe_bindings(change, issue):
    assert issue in programmatic_checks(source(), proposal(**change))["issues"]


def test_repeated_quote_is_ambiguous():
    assert "missing_or_ambiguous_exact_quote" in programmatic_checks(source(source()["body"] * 2), proposal())["issues"]


def test_legacy_purpose_scope_is_preserved():
    claim=proposal(text="Jason Lemkin discourages raising prices as a growth strategy.", object="raising prices",
                   quote="Raising Prices Isn’t a Growth Strategy.",conditions=[],
                   legacy_structure={"statement":{"scope":[["purpose","growth strategy"]]}})
    assert programmatic_checks(source(claim.quote),claim)["passed"]


def test_partial_condition_list_cannot_be_treated_as_sufficient_advice():
    claim=proposal(text="Jason Lemkin recommends features when the deal is big.",quote="Consider features if:",conditions=["if"],object="building features")
    document=source("Consider features if:\nThey help others.\nThey fit the roadmap.\nThe CEO agrees.\nIf all 3 criteria are met, consider it.")
    issues=programmatic_checks(document,claim)["issues"]
    assert "evidence_ends_before_required_conditions" in issues
    assert "incomplete_multi_condition_recommendation" in issues


def test_discouragement_cannot_reverse_an_explicit_recommendation():
    document = source("At this point, you should start investing in brand, even if it feels like a waste.")
    claim = proposal(text="Jason Lemkin discourages investing in brand when resources are scarce.",
                     predicate="discourages", object="investing in brand when resources are scarce",
                     quote=document["body"], conditions=[])
    issues = programmatic_checks(document, claim)["issues"]
    assert "affirmative_advice_conflicts_with_discouragement" in issues


def test_fact_about_bad_behavior_is_not_automatically_advice():
    document = source("Expect some lies, and a lot of stretching of the truth. Unfortunately.")
    claim = proposal(text="Jason Lemkin discourages expecting zero lies from sales reps.",
                     predicate="discourages", object="expecting zero lies from sales reps",
                     quote=document["body"], conditions=[])
    assert "discouragement_not_explicitly_supported" in programmatic_checks(document, claim)["issues"]


def test_not_necessary_is_not_a_discouragement():
    quote = "The data for us shows you don’t need to show up in person to close the deal."
    document = source(quote)
    claim = proposal(text="Jason Lemkin discourages relying on in-person visits to close deals.",
                     predicate="discourages", object="relying on in-person visits to close deals",
                     quote=quote, conditions=[])
    assert "nonnecessity_not_discouragement" in programmatic_checks(document, claim)["issues"]


def test_tweet_attribution_is_not_inherited_from_the_article_byline():
    document = source('"A Great VP of Engineering must have been a great IC."\npic.twitter.com/example\n— SaaStr')
    claim = proposal(text="Jason Lemkin recommends hiring a great IC as VP of Engineering.",
                     object="hiring a great IC as VP of Engineering", quote=document["body"])
    assert "third_party_social_post_attribution_ambiguous" in programmatic_checks(document, claim)["issues"]


def test_enumerated_conditions_must_all_appear_in_structured_conditions():
    quote = "Do not build it if:\nThe customer won't pay up.\nIt is not important enough for them."
    document = source(quote)
    claim = proposal(text="Jason Lemkin discourages building it if it is not important enough.",
                     quote=quote, object="building it",
                     conditions=["It is not important enough for them."])
    assert "condition_list_item_omitted" in programmatic_checks(document, claim)["issues"]


def test_numeric_comparator_and_period_must_be_supported():
    quote = "If you have > 50% of ARR in cash, that is usually enough."
    document = source(quote)
    claim = proposal(text="Jason Lemkin discourages having less than 50% of ARR in cash.",
                     quote=quote, object="having less than 50% of ARR in cash", conditions=[],
                     quantities=[{"surface":"50%","subject":"ARR","metric":"percentage","period":"cash"}])
    issues = programmatic_checks(document, claim)["issues"]
    assert "numerical_comparator_not_supported" in issues
    assert "quantity_period_is_not_temporal" in issues


def test_model_cannot_supply_approval_field():
    with pytest.raises(ValidationError):
        Proposal.model_validate({**proposal().model_dump(), "human_approved": True})


def test_semantic_uncertainty_does_not_pass():
    class Model:
        def request(self, *_):
            return Verdict(**{**{dimension: "supported" for dimension in DIMENSIONS}, "conditions": "uncertain",
                              "reason": "The conditional scope cannot be established from the context.", "missing_qualifications": []}), {}
    assert verify_claim(source(), proposal(), Model())["decision"] == "review_required"


def test_replay_uses_recorded_response_without_new_inference(tmp_path):
    verdict = {**{dimension: "supported" for dimension in DIMENSIONS}, "reason": "All structured fields are supported by the supplied evidence.", "missing_qualifications": []}
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"done": True, "done_reason": "stop", "message": {"content": json.dumps(verdict)}}
    first = RecordedModel(tmp_path, post=lambda *_args, **_kwargs: Response())
    first.request("test", "Verify", {}, Verdict)
    second = RecordedModel(tmp_path, post=lambda *_args, **_kwargs: pytest.fail("Replay made a new call"))
    second.request("test", "Verify", {}, Verdict)
    assert first.calls == 1 and second.calls == 0


def test_one_positive_cannot_enable_automatic_generation():
    cases = [{"case_id": "a", "source_id": "s", "human_label": "accept", "reviewer": "Andrea", "review_reference": "test"}]
    report = calibration_report(cases, [{"case_id": "a", "decision": "automatic_pass_candidate"}])
    assert report["precision"] == 1
    assert report["passed"] is False
    assert report["precision_wilson_95"][0] < .5


def test_false_positive_blocks_gate_even_if_average_accuracy_is_high():
    cases = [{"case_id": str(i), "source_id": str(i % 3), "human_label": "accept" if i < 10 else "reject",
              "reviewer": "Andrea", "review_reference": "test"} for i in range(20)]
    results = [{"case_id": str(i), "decision": "automatic_pass_candidate" if i < 11 else "automatic_reject"} for i in range(20)]
    assert calibration_report(cases, results)["passed"] is False


def test_unicode_windows_remain_bounded_without_dropping_text():
    body = "a🙂é " * 1000
    settings = Settings(window_bytes=128, overlap_bytes=20)
    spans = list(windows(body, settings))
    assert all(len(text.encode()) <= 128 and body[start:end] == text for start, end, text in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(body)
    assert all(left[1] >= right[0] for left, right in zip(spans, spans[1:]))
