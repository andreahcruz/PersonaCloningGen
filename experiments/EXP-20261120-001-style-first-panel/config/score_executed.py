"""Score the drafts written by the executed checkpoint-250 panel."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    "style_panel", Path(__file__).resolve().parent / "panel.py"
)
panel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(panel)


def main() -> None:
    topics = {
        row["id"]: row
        for row in panel.read_jsonl(panel.EXP / "FROZEN_PANEL.jsonl")
        if row["split"] == "development"
    }
    generations = [
        row
        for row in panel.read_jsonl(panel.EXP / "raw" / "generations.jsonl")
        if row.get("split") == "development" and row["id"] in topics
    ]
    if len(generations) != 40:
        raise RuntimeError(f"expected 40 executed drafts, found {len(generations)}")
    style_profile, perspective_profile, references = panel.october_profiles()
    blogs = {row["id"]: row for row in panel.load_blogs()}
    sample = [
        row["body"]
        for row in blogs.values()
        if row["split"] == "train" and row["authorship"] == "ordinary_source_record" and row["words"] >= 80
    ][:200]
    gram_centroid = panel.author_centroid_grams(sample)
    rhetorical_mean = panel.mean_bigram_distribution(sample)
    scored = []
    for row in generations:
        item = panel.score_components(
            row["answer"],
            row["title"],
            style_profile,
            perspective_profile,
            gram_centroid,
            rhetorical_mean,
            row.get("instruction") or "",
        )
        item.update(
            {
                "id": row["id"],
                "condition": row["condition"],
                "stratum": row["stratum"],
                "title": row["title"],
                "stop_reason": row.get("stop_reason"),
                "seconds": row.get("seconds"),
                "generated_tokens_including_stop": row.get("generated_tokens_including_stop"),
            }
        )
        scored.append(item)
    panel.write_jsonl(panel.EXP / "metrics" / "development_scores.jsonl", scored)
    by_condition: dict[str, dict[str, dict]] = {}
    for row in scored:
        by_condition.setdefault(row["condition"], {})[row["id"]] = row
    metrics = (
        "october_style",
        "october_style_first_200",
        "october_perspective",
        "char_ngram_distance",
        "rhetorical_l1",
        "topic_jaccard",
        "local_coherence",
        "repeat_rate",
        "words",
    )
    contrasts = {}
    for condition, rows in sorted(by_condition.items()):
        if condition == "A":
            continue
        keys = sorted(set(rows) & set(by_condition["A"]))
        contrasts[condition] = {}
        for metric in metrics:
            values = []
            for key in keys:
                left = by_condition["A"][key].get(metric)
                right = rows[key].get(metric)
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    values.append(right - left)
            summary = panel.bootstrap_mean(values)
            summary["direction"] = "condition minus A"
            contrasts[condition][metric] = summary
        contrasts[condition]["copy_12_from_prompt"] = sum(1 for key in keys if rows[key]["shared_12gram"] >= 12)
        contrasts[condition]["stop"] = dict(Counter(rows[key]["stop_reason"] for key in keys))
    selected = []
    for condition, summary in contrasts.items():
        style = summary["october_style"]
        short = summary["october_style_first_200"]
        topic = summary["topic_jaccard"]
        if (
            style["mean"] is not None
            and style["mean"] <= -0.05
            and style["hi"] is not None
            and style["hi"] < 0
            and (short["mean"] is None or short["mean"] < 0.05)
            and summary["copy_12_from_prompt"] <= 1
            and (topic["mean"] is None or topic["mean"] >= -0.05)
        ):
            selected.append(condition)
    stops = dict(Counter(row["stop_reason"] for row in scored))
    report = {
        "split": "development",
        "n_topics": len(by_condition["A"]),
        "n_drafts": len(scored),
        "october_reference_blogs": len(references),
        "stop_reasons": stops,
        "sentence_final": {
            condition: sum(bool(row["sentence_final"]) for row in rows.values()) / len(rows)
            for condition, rows in by_condition.items()
        },
        "mean_words": {
            condition: sum(row["words"] for row in rows.values()) / len(rows)
            for condition, rows in by_condition.items()
        },
        "contrasts": contrasts,
        "selected_for_confirmation": selected,
        "confirmation_generated": False,
        "selection_rule": "October full-draft style delta <= -0.05 and 95% interval entirely below zero, first-200 style delta below +0.05, at most one 12-gram copy of the prompt, topic Jaccard not down by more than 0.05.",
        "promotion": "not automatic",
    }
    panel.write_json(panel.EXP / "metrics" / "development_contrasts.json", report)
    print(json.dumps({
        "selected": selected,
        "stops": stops,
        "words": report["mean_words"],
        "style": {key: contrasts[key]["october_style"] for key in contrasts},
        "style_200": {key: contrasts[key]["october_style_first_200"] for key in contrasts},
        "perspective": {key: contrasts[key]["october_perspective"] for key in contrasts},
        "topic": {key: contrasts[key]["topic_jaccard"] for key in contrasts},
        "coherence": {key: contrasts[key]["local_coherence"] for key in contrasts},
        "ngram": {key: contrasts[key]["char_ngram_distance"] for key in contrasts},
        "rhetoric": {key: contrasts[key]["rhetorical_l1"] for key in contrasts},
    }, indent=2))


if __name__ == "__main__":
    main()
