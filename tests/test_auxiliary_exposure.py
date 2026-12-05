"""The auxiliary ablation replaces 89 visits and leaves every complete article unchanged."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
NEW = REPO / "experiments/EXP-20261114-002-auxiliary-exposure-ablation/config/execution_dataset.jsonl"
ADMITTED = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLUSTER = re.compile(r"echosign|adobe sign", re.I)


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def task_key(row):
    return row["source"] if row["task"] == "complete_short" else row["task"]


def test_complete_articles_and_the_89_replacements():
    control = read_jsonl(CONTROL)
    updated = read_jsonl(NEW)
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    assert len(control) == len(updated) == 4016
    articles = replaced = unchanged = 0
    replaced_counts = {}
    for old, new in zip(control, updated):
        if old == new:
            unchanged += 1
            if old.get("task") == "complete_article":
                articles += 1
            continue
        assert old["task"] != "complete_article"
        assert task_key(old) in {"opening", "continuation", "x", "linkedin"}
        assert new["task"] == old["task"] and task_key(new) == task_key(old)
        assert new["output"] == admitted[new["source_document_id"]]["body"][new["span"][0]:new["span"][1]]
        body = admitted[new["source_document_id"]]["body"]
        assert CLUSTER.search(body) is None
        assert CLUSTER.search(admitted[old["source_document_id"]]["body"])
        replaced += 1
        replaced_counts[task_key(old)] = replaced_counts.get(task_key(old), 0) + 1
    assert articles == 1600
    assert replaced == 89
    assert replaced_counts == {"opening": 49, "continuation": 33, "x": 4, "linkedin": 3}
    assert unchanged == 4016 - 89
    assert all(row["split"] == "validation" for row in updated[4000:])
