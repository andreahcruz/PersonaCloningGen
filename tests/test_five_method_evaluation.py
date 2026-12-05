import pytest

from tools.evaluate_five_methods import METHODS, outcome, request_payload, summarize
from tools.prepare_ontology_gold_eval import prepare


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
    assert report["methods"]["model_f"]["checked_completion_rate_all"] == 0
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


def test_gold_preparation_preserves_thirty_briefs_without_inventing_evidence(tmp_path):
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "data/openai_ft/lemkin_gold_eval.jsonl"
    packet = prepare(source, tmp_path / "gold.json")
    assert len(packet["questions"]) == 30
    assert packet["questions"][0]["id"] == "gold_001"
    assert packet["questions"][0]["reference_review"]["status"] == "provided_not_evidence_adjudicated"
    assert packet["questions"][0]["answerability"] == "unknown"


def test_outcome_keeps_format_failure_separate_from_draft_presence():
    response = {"status": "complete", "draft": "A draft.",
                "checks": {"format_compliance": {"status": "fail"}, "completion": {"status": "pass"}}}
    row = outcome({"question_id": "q1", "method": "ontology_rag", "payload": {}}, response, None, 1)
    assert row["completed"]
    assert not row["format_pass"]
    assert row["completion_pass"]


def test_checked_completion_does_not_count_format_failing_draft():
    questions = [{"id": "q1", "answerability": "unknown"}]
    response = {"status": "complete", "draft": "A draft.",
                "checks": {"format_compliance": {"status": "fail"},
                           "completion": {"status": "pass"}}}
    rows = [outcome({"question_id": "q1", "method": method, "payload": {}},
                    response, None, 1) for method in METHODS]
    report = summarize(rows, questions)
    assert report["methods"]["ontology_rag"]["coverage_all"] == 1
    assert report["methods"]["ontology_rag"]["checked_completion_rate_all"] == 0


def test_gold_references_never_enter_generation_requests():
    question = {"format": "blog_draft", "topic": "When to hire sales?",
                "audience": "Founders", "goal": "Explain", "cta": "none", "k": 4,
                "reference_review": {"answer": "private gold answer",
                                     "expected_facts": ["private scoring fact"]}}
    payloads = [request_payload(question, method) for method in METHODS]
    assert len({tuple((key, value) for key, value in payload.items() if key != "method")
                for payload in payloads}) == 1
    assert all("private" not in str(payload) for payload in payloads)
