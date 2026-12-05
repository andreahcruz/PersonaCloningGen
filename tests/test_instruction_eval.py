from host_finetune.instruction_eval import (
    FORMAT_FLOORS,
    bootstrap_interval,
    cell_scores,
    first_records,
    format_adherent,
    judge_request,
    paired_group_differences,
    summarize,
)


def test_format_floors_are_task_specific_and_fixed():
    assert FORMAT_FLOORS["complete_blog"] == {"min_words": 40, "min_sentences": 3}
    prose = (
        "Hire slowly and write down the motion before the search starts. "
        "Review the first calls together before adding headcount. "
        "A quota comes after the motion is real and the manager can explain it to a new hire. "
        "Keep the first rep beside you until the same story shows up in the notes."
    )
    assert format_adherent("complete_blog", prose)
    assert format_adherent("complete_blog", "- Hire\n- Sell") is False
    assert format_adherent("opening", "Hire for the sales motion you already understand before you add a second person now.")
    assert format_adherent("continuation", "- only\n- bullets") is False


def test_empty_generation_scores_one_and_failed_judge_stays_missing():
    scores, status = cell_scores("  ", {"coherence": 5}, True)
    assert status == "empty_generation" and scores["coherence"] == 1
    missing, state = cell_scores("A real paragraph about hiring.", None, False)
    assert missing is None and state == "judge_missing"


def test_paired_interval_uses_group_means_and_frozen_seed():
    rows = []
    for group, control, independent in (("g1", 2, 4), ("g2", 3, 3)):
        for seed in (42, 43, 44):
            rows.append({"group_id": group, "arm": "control", "mean": control, "seed": seed})
            rows.append({"group_id": group, "arm": "independent", "mean": independent, "seed": seed})
    diffs = paired_group_differences(rows)
    assert [item["difference"] for item in diffs] == [2, 0] or sorted(item["difference"] for item in diffs) == [0, 2]
    interval = bootstrap_interval([item["difference"] for item in diffs], draws=200, seed=298)
    again = bootstrap_interval([item["difference"] for item in diffs], draws=200, seed=298)
    assert interval == again
    assert interval["low"] <= interval["estimate"] <= interval["high"]


def test_judge_request_hides_the_arm():
    body = judge_request("Write a blog post about the first sales hire", "Hire for a motion you know.")
    setup = body["body"]["messages"][0]["content"].lower()
    assert "control" not in setup
    assert "independent" not in setup
    ordinary = judge_request(
        "Write about an independent contractor",
        "Quality control is the point of the review.",
    )
    assert ordinary["body"]["messages"][1]["content"]


def test_first_record_wins_when_a_cell_is_repeated():
    rows = [
        {"arm": "control", "id": "a", "seed": 42, "mean": 2},
        {"arm": "control", "id": "a", "seed": 42, "mean": 5},
    ]
    assert [row["mean"] for row in first_records(rows)] == [2]


def test_missing_judge_blocks_primary_ranking():
    records = [
        {"task": "complete_blog", "group_id": "g", "arm": "control", "seed": 42, "id": "a", "mean": 3, "status": "judged", "format_ok": True, "repetition": 0.0, "style_distance": 1.0},
        {"task": "complete_blog", "group_id": "g", "arm": "independent", "seed": 42, "id": "a", "mean": None, "status": "judge_missing", "format_ok": True, "repetition": 0.0, "style_distance": 1.0},
    ]
    summary = summarize(records)
    assert summary["by_task"]["complete_blog"]["ranking_blocked"] is True
    assert summary["primary_improvement"] is False
    assert summary["factual_support"].startswith("unavailable")
