from tools.ontology_extraction_v9 import TypedSpanClaim
from tools.replay_ontology_advice_subjects import normalize


def proposal(**changes):
    base = {"text": "Jason Lemkin recommends demoing upcoming features.",
            "subject": "demoing upcoming features", "speaker": "Jason Lemkin",
            "predicate": "recommends", "object": "demoing upcoming features",
            "supporting_spans": ["s1"], "conditions": [], "time": None, "quantities": []}
    return TypedSpanClaim.model_validate({**base, **changes})


def test_normalization_changes_only_structured_author_subject():
    original = proposal()
    repaired = normalize(original)
    assert repaired is not None
    assert repaired.subject == "Jason Lemkin"
    assert repaired.model_dump(exclude={"subject"}) == original.model_dump(exclude={"subject"})


def test_normalization_cannot_invent_author_speech_or_rewrite_claim():
    assert normalize(proposal(text="Demo upcoming features.")) is None
    assert normalize(proposal(speaker="Another founder")) is None
    assert normalize(proposal(subject="Jason Lemkin")) is None
