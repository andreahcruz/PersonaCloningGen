"""Score the frozen panel against condition A. October code is called, not edited."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare import articles, load_cleaned  # noqa: E402
from common import (  # noqa: E402
    EXP,
    STYLE_MARGIN,
    char_distance,
    char_grams,
    content_words,
    jaccard,
    load_profiles,
    mean_vector,
    october_bundle,
    paired,
    read_jsonl,
    title_recall,
    transition_counts,
    transition_distance,
    write_json,
)
from host_finetune.train_only_index import longest_shared_word_span  # noqa: E402


def added_text(topic: dict, condition: str, rules: dict) -> str:
    if condition == "A":
        return ""
    if condition == "F":
        return rules["revision_template"].split("Draft:")[0]
    base = topic["conditions"]["A"]
    return topic["conditions"].get(condition, "").replace(base, "", 1)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    rules = json.loads((EXP / "FROZEN_RULES.json").read_text(encoding="utf-8"))
    topics = {row["prompt_id"]: row for row in read_jsonl(EXP / "FROZEN_TOPICS.jsonl") if row["stage"] == stage}
    targets = {row["id"]: row["body"] for row in read_jsonl(EXP / "raw" / "targets.jsonl")}
    drafts = [
        row for row in read_jsonl(EXP / "raw" / "generations.jsonl")
        if row.get("stage") == stage and row.get("answer") and row["prompt_id"] in topics
    ]
    style_profile, perspective_profile, _refs = load_profiles()
    train_bodies = [row["body"] for row in articles(load_cleaned()) if row["split"] == "train"][:400]
    char_centroid = mean_vector([char_grams(text) for text in train_bodies])
    move_centroid = mean_vector(
        [
            {
                key: value / (sum(transition_counts(text).values()) or 1)
                for key, value in transition_counts(text).items()
            }
            for text in train_bodies
        ]
    )
    scored = []
    for row in drafts:
        topic = topics[row["prompt_id"]]
        metrics = october_bundle(row["answer"], style_profile, perspective_profile)
        source = targets[row["source_id"]]
        extra = added_text(topic, row["condition"], rules)
        metrics.update(
            {
                "char_distance": char_distance(row["answer"], char_centroid),
                "transition_distance": transition_distance(row["answer"], move_centroid),
                "title_recall": title_recall(row["title"], row["answer"]),
                "title_jaccard": jaccard(content_words(row["title"]), content_words(row["answer"])),
                "copy_span_vs_article": longest_shared_word_span(row["answer"], source),
                "copy_span_vs_prompt_addition": longest_shared_word_span(row["answer"], extra) if extra else 0,
                "boilerplate_related_posts": "related posts" in row["answer"].lower(),
            }
        )
        scored.append({**row, "metrics": metrics, "instruction": row.get("instruction")})
    by_topic: dict[str, dict[str, dict]] = {}
    for row in scored:
        by_topic.setdefault(row["prompt_id"], {})[row["condition"]] = row
    conditions = sorted({row["condition"] for row in scored if row["condition"] != "A"})
    lower_better = {
        "october_style",
        "october_style_100",
        "october_style_200",
        "october_perspective",
        "char_distance",
        "transition_distance",
        "repeated_sentence_rate",
        "copy_span_vs_article",
    }
    contrasts = {}
    for condition in conditions:
        contrasts[condition] = {}
        for metric in (
            "october_style",
            "october_style_100",
            "october_style_200",
            "october_perspective",
            "char_distance",
            "transition_distance",
            "title_recall",
            "adjacent_coherence",
            "repeated_sentence_rate",
            "words",
            "copy_span_vs_article",
        ):
            diffs = []
            for topic_id, group in by_topic.items():
                if "A" not in group or condition not in group:
                    continue
                left = group[condition]["metrics"].get(metric)
                right = group["A"]["metrics"].get(metric)
                if left is None or right is None:
                    continue
                diffs.append(float(left) - float(right))
            summary = paired(diffs, seed=20261120 + len(condition))
            summary["lower_is_closer"] = metric in lower_better
            contrasts[condition][metric] = summary
        copy_values = [
            group[condition]["metrics"]["copy_span_vs_article"]
            for group in by_topic.values()
            if condition in group
        ]
        add_values = [
            group[condition]["metrics"]["copy_span_vs_prompt_addition"]
            for group in by_topic.values()
            if condition in group
        ]
        contrasts[condition]["copy_median_article"] = sorted(copy_values)[len(copy_values) // 2] if copy_values else None
        contrasts[condition]["copy_median_prompt"] = sorted(add_values)[len(add_values) // 2] if add_values else None

    def passes(condition: str) -> bool:
        style = contrasts[condition]["october_style"]
        length = contrasts[condition]["october_style_200"]
        topic = contrasts[condition]["title_recall"]
        if style.get("mean_diff") is None or style.get("ci_high") is None:
            return False
        if not (style["mean_diff"] <= -STYLE_MARGIN and style["ci_high"] < 0):
            return False
        if length.get("ci_low") is not None and length["ci_low"] > STYLE_MARGIN:
            return False
        if topic.get("ci_high") is not None and topic["ci_high"] < -0.10:
            return False
        if (contrasts[condition]["copy_median_article"] or 0) >= 12:
            return False
        if (contrasts[condition]["copy_median_prompt"] or 0) >= 12:
            return False
        return True

    winners = [condition for condition in conditions if passes(condition)]
    winners.sort(key=lambda condition: contrasts[condition]["october_style"]["mean_diff"])
    selected = winners[0] if winners else None
    disagreement = {}
    for condition in conditions:
        cells = {"n": 0, "october_closer": 0, "char_disagrees": 0, "transition_disagrees": 0, "fixed200_disagrees": 0}
        for group in by_topic.values():
            if "A" not in group or condition not in group:
                continue
            october = group[condition]["metrics"]["october_style"] - group["A"]["metrics"]["october_style"]
            if abs(october) <= STYLE_MARGIN:
                continue
            cells["n"] += 1
            cells["october_closer"] += int(october < 0)
            for name, bucket in (
                ("char_distance", "char_disagrees"),
                ("transition_distance", "transition_disagrees"),
                ("october_style_200", "fixed200_disagrees"),
            ):
                other = group[condition]["metrics"][name] - group["A"]["metrics"][name]
                if other is None:
                    continue
                if (other < -STYLE_MARGIN) != (october < 0):
                    cells[bucket] += 1
        disagreement[condition] = cells
    payload = {
        "stage": stage,
        "n_topics": len(topics),
        "n_drafts": len(scored),
        "contrasts_condition_minus_A": contrasts,
        "gate_passes": winners,
        "selected": selected,
        "disagreement_with_october_style": disagreement,
    }
    write_json(EXP / "metrics" / f"{stage}_summary.json", payload)
    if stage == "dev":
        write_json(
            EXP / "metrics" / "confirm_plan.json",
            {
                "run": selected is not None,
                "condition": selected,
                "reason": "development gate passed" if selected else "no condition passed the frozen October style gate",
            },
        )
    print(json.dumps({"stage": stage, "drafts": len(scored), "selected": selected, "passes": winners}))


if __name__ == "__main__":
    main()
