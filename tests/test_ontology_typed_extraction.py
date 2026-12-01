import pytest
from pydantic import ValidationError

from tools.ontology_typed_extraction import TypedObservation, _scope_checks, time_bound_spans


def metric(**overrides):
    data = {
        "text": "Zoom's existing customers bought 30% more every year for 13 quarters.",
        "subject": "Zoom", "speaker": "Jason Lemkin", "predicate": "has_metric",
        "object": "existing customer purchases", "supporting_spans": ["s0"],
        "conditions": [], "time": "13 straight quarters",
        "quantities": [{"surface": "30%", "subject": "Zoom", "metric": "buy", "period": "every year"}],
    }
    data.update(overrides)
    return TypedObservation.model_validate(data)


def test_metric_requires_exactly_one_bound_quantity():
    with pytest.raises(ValidationError):
        metric(quantities=[])
    with pytest.raises(ValidationError):
        metric(quantities=metric().quantities * 2)


def test_metric_subject_and_period_must_be_in_evidence():
    claim = metric()
    quote = "Zoom’s existing customers buy 30% more every year — and have for 13 straight quarters!"
    assert _scope_checks(claim, quote) == []
    assert "metric_or_role_subject_not_in_evidence" in _scope_checks(claim, quote.replace("Zoom", "Salesforce"))
    wrong = metric(quantities=[{"surface": "30%", "subject": "Salesforce", "metric": "buy", "period": "every year"}])
    assert "quantity_subject_mismatch" in _scope_checks(wrong, quote)
    no_period = metric(quantities=[{"surface": "30%", "subject": "Zoom", "metric": "buy", "period": "this year"}])
    assert "measurement_period_missing_from_evidence" in _scope_checks(no_period, quote)
    blank_period = metric(quantities=[{"surface": "30%", "subject": "Zoom", "metric": "buy", "period": ""}])
    assert "measurement_period_missing_from_evidence" in _scope_checks(blank_period, quote)


def test_role_cannot_carry_numeric_quantity():
    with pytest.raises(ValidationError):
        metric(predicate="has_role")


def test_time_bound_input_excludes_periodless_figures():
    spans = time_bound_spans("73% of Salesforce bookings come from existing customers\nZoom customers buy 30% more every year")
    assert list(spans) == ["s1"]


def test_selected_evidence_numbers_cannot_disappear_from_claim():
    claim = metric(text="Zoom's existing customers bought 30% more every year.")
    quote = "#3. Zoom’s existing customers buy 30% more every year — and have for 13 straight quarters!"
    assert "numeric_context_omitted_from_claim" in _scope_checks(claim, quote)
