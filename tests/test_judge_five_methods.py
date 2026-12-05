import pytest

from tools.judge_five_methods import METHODS, summarize, validate_judgment


def _judgment(with_sources=False):
    return {"reference_correctness": 3,
            "source_faithfulness": "supported" if with_sources else "not_applicable",
            "source_card_alignment": "accurate" if with_sources else "not_applicable",
            "unsupported_assertions": [], "missing_reference_facts": ["one fact"],
            "reason": "Limited rubric match."}


def test_source_judgment_cannot_be_invented_without_source_cards():
    with pytest.raises(ValueError, match="without source"):
        validate_judgment(_judgment(with_sources=True), False)


def test_refusal_is_retained_but_not_graded_as_correct():
    questions = [{"id": "q1", "ontology_coverage": "sufficient"},
                 {"id": "q2", "ontology_coverage": "insufficient"}]
    rows = []
    for question in questions:
        for method in METHODS:
            refused = question["id"] == "q2" and method == "ontology_rag"
            rows.append({"question_id": question["id"], "method": method,
                         "status": "insufficient_evidence" if refused else "complete",
                         "judge_status": "not_scored" if refused else "complete",
                         "judgment": None if refused else _judgment()})
    report = summarize(rows, questions)
    ontology = report["all_questions"]["ontology_rag"]
    assert ontology["questions"] == 2
    assert ontology["completed_and_graded"] == 1
    assert ontology["refused"] == 1
    assert ontology["provisional_mean_correctness_0_to_4"] == 3
    assert report["ontology_supported_subset"]["question_ids"] == ["q1"]
