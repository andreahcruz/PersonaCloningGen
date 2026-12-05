import hashlib

from research.ontology_validation_v11 import ProposalV11, programmatic_checks_v11


def source(body):
    return {"body": body, "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "split": "train", "chroma_ids": ["train_1"], "author_status": "human_admitted"}


def observation(body, **changes):
    value = {"text": "Acme grew revenue from existing customers.", "subject": "Acme",
             "speaker": "Jason Lemkin", "predicate": "observes",
             "object": "grew revenue from existing customers", "quote": body,
             "conditions": [], "time": None, "quantities": []}
    value.update(changes)
    return ProposalV11.model_validate(value)


def test_observation_passes_without_becoming_advice():
    body = "Acme grew revenue from existing customers."
    assert programmatic_checks_v11(source(body), observation(body))["passed"]


def test_observation_rejects_invented_number_and_wrong_speaker():
    body = "Acme grew revenue from existing customers."
    claim = observation(body, text="Acme grew revenue by 20% from existing customers.",
                        speaker="A customer")
    issues = programmatic_checks_v11(source(body), claim)["issues"]
    assert "claim_number_absent_from_quote" in issues
    assert "observation_speaker_is_not_admitted_author" in issues


def test_observation_cannot_launder_advice_or_hypothetical():
    body = "Imagine Acme grew revenue from existing customers."
    claim = observation(body, text="Acme should grow revenue from existing customers.")
    issues = programmatic_checks_v11(source(body), claim)["issues"]
    assert "advice_mislabeled_as_observation" in issues
    assert "hypothetical_not_observation" in issues


def test_existing_predicate_retains_v9_gate():
    body = "Customers commonly ask for features."
    claim = observation(body, text="Jason Lemkin recommends asking for features.",
                        subject="Jason Lemkin", predicate="recommends", object="asking for features")
    assert "observation_not_explicit_author_advice" in programmatic_checks_v11(source(body), claim)["issues"]
