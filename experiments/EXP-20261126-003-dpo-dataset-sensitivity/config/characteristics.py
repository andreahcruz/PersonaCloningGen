"""Compare the original and two new preference sets. Does not print article text."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)

ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
REPLAY = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/metrics/seed_299_panel.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def panel_summary(rows: list[dict]) -> dict:
    base = {row["id"]: row for row in rows if row["step"] == 0}
    out = []
    for step in (0, 6, 12, 18, 24):
        items = [row for row in rows if row["step"] == step]
        chosen, rejected, margins, shares = [], [], [], []
        for row in items:
            start = base[row["id"]]
            chosen_delta = row["chosen_logprob"] - start["chosen_logprob"]
            rejected_delta = row["rejected_logprob"] - start["rejected_logprob"]
            margin = 0.1 * (chosen_delta - rejected_delta)
            chosen.append(chosen_delta)
            rejected.append(rejected_delta)
            margins.append(margin)
            if margin:
                shares.append((-0.1 * rejected_delta) / margin)
        out.append({
            "step": step,
            "mean_chosen_delta": mean(chosen),
            "mean_rejected_delta": mean(rejected),
            "mean_margin": mean(margins),
            "mean_share_from_rejected_drop": mean(shares) if shares else None,
            "pairs_rejected_down": sum(delta < 0 for delta in rejected),
            "pairs_chosen_up": sum(delta > 0 for delta in chosen),
        })
    return {"checkpoints": out, "final_loss_not_included": True}


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    sets = {
        "original": read_jsonl(ORIGINAL),
        "dataset_a": read_jsonl(EXP / "raw/pairs_a.jsonl"),
        "dataset_b": read_jsonl(EXP / "raw/pairs_b.jsonl"),
    }
    profiles = {}
    for name, rows in sets.items():
        chosen_words = [row["chosen_words"] for row in rows]
        rejected_words = [row["rejected_words"] for row in rows]
        dear = sum(str(row["title"]).lower().startswith("dear saastr") for row in rows)
        style_gaps, perspective_gaps, overlaps, topics = [], [], [], []
        for row in rows:
            style_gaps.append(style_distance(row["rejected"], style) - style_distance(row["chosen"], style))
            perspective_gaps.append(style_distance(row["rejected"], perspective) - style_distance(row["chosen"], perspective))
            chosen_grams, rejected_grams = suite.grams(row["chosen"]), suite.grams(row["rejected"])
            overlaps.append(len(chosen_grams & rejected_grams) / max(1, len(chosen_grams | rejected_grams)))
            topics.append(suite.topic_coverage(row["title"], row["rejected"]))
        profiles[name] = {
            "ids": [row["id"] for row in rows],
            "dear_titles": dear,
            "mean_chosen_words": round(mean(chosen_words), 1),
            "mean_rejected_words": round(mean(rejected_words), 1),
            "mean_style_gap_rejected_minus_chosen": round(mean(style_gaps), 3),
            "mean_perspective_gap_rejected_minus_chosen": round(mean(perspective_gaps), 3),
            "mean_lexical_jaccard": round(mean(overlaps), 3),
            "mean_rejected_topic_coverage": round(mean(topics), 3),
        }
    margins = {
        "dataset_a": panel_summary(read_jsonl(EXP / "metrics/dataset_a_panel.jsonl")),
        "dataset_b": panel_summary(read_jsonl(EXP / "metrics/dataset_b_panel.jsonl")),
        "original_replay": panel_summary(read_jsonl(REPLAY)),
    }
    truncation = {}
    for name in ("a", "b"):
        rows = read_jsonl(EXP / "metrics" / f"dataset_{name}_panel.jsonl")
        step0 = [row for row in rows if row["step"] == 0]
        truncation[f"dataset_{name}"] = {
            "chosen_truncated": sum(row["chosen_truncated"] for row in step0),
            "rejected_truncated": sum(row["rejected_truncated"] for row in step0),
            "mean_chosen_completion_tokens": round(mean([row["chosen_completion_tokens"] for row in step0]), 1),
            "mean_rejected_completion_tokens": round(mean([row["rejected_completion_tokens"] for row in step0]), 1),
            "mean_reference_chosen_minus_rejected": round(mean([
                row["chosen_logprob"] - row["rejected_logprob"] for row in step0
            ]), 3),
            "mean_reference_per_token_chosen_minus_rejected": round(mean([
                row["chosen_per_token"] - row["rejected_per_token"] for row in step0
            ]), 4),
        }
    summary = {"profiles": profiles, "margins": margins, "truncation": truncation, "swaps": json.loads((EXP / "metrics/rejection_swaps.json").read_text(encoding="utf-8"))}
    (EXP / "metrics" / "dataset_characteristics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"profiles": profiles, "truncation": truncation, "step24": {
        name: item["checkpoints"][-1] for name, item in margins.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
