import pytest

from tools.evaluate_five_methods import METHODS, outcome, summarize


def test_all_methods_share_one_denominator_and_failures_are_retained():
    questions = [
        {"id": "q1", "answerability": "answerable", "reference_review": {"status": "pending"}},
        {"id": "q2", "answerability": "unanswerable", "reference_review": {"status": "pending"}},
    ]
    rows = []
    for question in questions:
        for method in METHODS:
            response = {"status": "complete", "draft": "A complete answer."} if question["id"] == "q1" else {
                "status": "insufficient_evidence", "draft": None}
            error = None
            if method == "model_f" and question["id"] == "q1":
                response, error = None, "HTTP 503: unavailable"
            rows.append(outcome({"question_id": question["id"], "method": method, "payload": {}}, response, error, 2))
    report = summarize(rows, questions, hourly_rate=1.8)
    assert report["reference_status"] == "provisional_unreviewed"
    assert report["rows"] == 10
    assert report["methods"]["model_f"]["requests"] == 2
    assert report["methods"]["model_f"]["failed_requests"] == 1
    assert report["methods"]["model_f"]["coverage_answerable"] == 0
    assert report["methods"]["model_f"]["appropriate_refusals"] == 1
    assert report["methods"]["model_f"]["correctness"] is None
    assert report["methods"]["model_f"]["estimated_compute_cost_usd"] == 0.002


def test_missing_method_cannot_be_summarized_as_a_full_comparison():
    questions = [{"id": "q1", "answerability": "answerable"}]
    rows = [outcome({"question_id": "q1", "method": method, "payload": {}},
                    {"status": "complete", "draft": "Answer."}, None, 1) for method in METHODS[:-1]]
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows, questions)


def test_ontology_subset_keeps_same_five_methods_and_unknown_answerability():
    questions = [
        {"id": "q1", "answerability": "source_evidence_available", "ontology_coverage": "sufficient"},
        {"id": "q2", "answerability": "source_evidence_available", "ontology_coverage": "insufficient"},
    ]
    rows = [outcome({"question_id": q["id"], "method": method, "payload": {}},
                    {"status": "insufficient_evidence", "draft": None}, None, 1)
            for q in questions for method in METHODS]
    report = summarize(rows, questions)
    assert report["unknown_answerability_questions"] == 2
    assert report["ontology_supported_subset"]["question_ids"] == ["q1"]
    assert all(value["requests"] == 1 for value in report["ontology_supported_subset"]["methods"].values())
    assert report["methods"]["ontology_rag"]["refusal_rate_all"] == 1
    assert report["methods"]["ontology_rag"]["citation_accuracy"] is None
