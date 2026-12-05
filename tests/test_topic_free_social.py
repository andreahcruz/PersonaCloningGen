"""The topic-free social rewrite touches only X and LinkedIn instructions."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREPARE = REPO / "experiments/EXP-20261113-002-topic-free-social/config/prepare_dataset.py"
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def load_prepare():
    spec = importlib.util.spec_from_file_location("topic_free_prepare", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_social_instructions_change():
    module = load_prepare()
    rows = []
    with CONTROL.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    rewritten = [module.rewrite_row(row, index) for index, row in enumerate(rows)]
    assert module.diff_report(rows, rewritten) == {"x": 700, "linkedin": 300, "unchanged": 3016}
    assert rewritten[0]["output"] == rows[0]["output"]
    social = [row for row in rewritten[:4000] if row["source"] in {"x", "linkedin"}]
    assert {row["instruction"] for row in social if row["source"] == "x"} == {module.X_NEW}
    assert {row["instruction"] for row in social if row["source"] == "linkedin"} == {module.LINKEDIN_NEW}
    blogs = [row for row in rewritten if row["source"] == "blog"]
    assert all(row["instruction"] == original["instruction"] and row["output"] == original["output"] for row, original in zip(blogs, [item for item in rows if item["source"] == "blog"]))
