"""Score the frozen panel. October functions come from voice_distance. No combined score."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from panel import (  # noqa: E402
    EXP,
    author_centroid_grams,
    bootstrap_mean,
    load_blogs,
    mean_bigram_distribution,
    october_profiles,
    read_jsonl,
    score_components,
    write_json,
)

METRICS = (
    "october_style",
    "october_style_first_200",
    "october_perspective",
    "char_ngram_distance",
    "rhetorical_l1",
    "topic_jaccard",
    "local_coherence",
    "words",
    "repeat_rate",
    "shared_12gram",
)
LOWER = {
    "october_style",
    "october_style_first_200",
    "october_perspective",
    "char_ngram_distance",
    "rhetorical_l1",
    "repeat_rate",
    "shared_12gram",
}


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "development"
    topics = {row["id"]: row for row in read_jsonl(EXP / "FROZEN_PANEL.jsonl") if row["split"] == split}
    drafts = [
        row for row in read_jsonl(EXP / "raw" / "generations.jsonl")
        if row.get("split") == split and row.get("answer") and row.get("id") in topics
    ]
    bodies = {row["id"]: row["body"] for row in load_blogs()}
    style, perspective, _refs = october_profiles()
    train = [row["body"] for row in load_blogs() if row["split"] == "train" and row["words"] >= 80][:400]
    grams = author_centroid_grams(train)
    moves = mean_bigram_distribution(train)
    scored = []
    for row in drafts:
        topic = topics[row["id"]]
        added = ""
        if row["condition"] != "A":
            added = topic["conditions"].get(row["condition"], "")
            if row["condition"] == "F":
                added = (row.get("instruction") or "").split("Draft:", 1)[0]
        metrics = score_components(
            row["answer"],
            row["title"],
            style,
            perspective,
            grams,
            moves,
            copy_against=bodies[row["id"]],
        )
        prompt_span = score_components(
            row["answer"], topic["title"], style, perspective, grams, moves, copy_against=added
        )["shared_12gram"] if added else 0
        metrics["shared_12gram_prompt"] = prompt_span
        metrics["boilerplate_hits"] = metrics["boilerplate_hits"]
        scored.append({
            "split": row["split"],
            "id": row["id"],
            "condition": row["condition"],
            "seed": row["seed"],
            "stop_reason": row.get("stop_reason"),
            "words": metrics["words"],
            "metrics": metrics,
        })
    by_id: dict[str, dict] = {}
    for row in scored:
        by_id.setdefault(row["id"], {})[row["condition"]] = row
    conditions = sorted({row["condition"] for row in scored if row["condition"] != "A"})
    contrasts = {}
    for condition in conditions:
        contrasts[condition] = {}
        for metric in METRICS:
            diffs = []
            for group in by_id.values():
                if "A" not in group or condition not in group:
                    continue
                left = group[condition]["metrics"].get(metric)
                right = group["A"]["metrics"].get(metric)
                if left is None or right is None:
                    continue
                diffs.append(float(left) - float(right))
            summary = bootstrap_mean(diffs, seed=20261120)
            summary["lower_is_better"] = metric in LOWER
            contrasts[condition][metric] = summary
        prompt_spans = [group[condition]["metrics"]["shared_12gram_prompt"] for group in by_id.values() if condition in group]
        contrasts[condition]["median_prompt_span"] = sorted(prompt_spans)[len(prompt_spans) // 2] if prompt_spans else None
        article_spans = [group[condition]["metrics"]["shared_12gram"] for group in by_id.values() if condition in group]
        contrasts[condition]["median_article_span"] = sorted(article_spans)[len(article_spans) // 2] if article_spans else None
    winners = []
    for condition, block in contrasts.items():
        style_gap = block["october_style"]
        length_gap = block["october_style_first_200"]
        topic_gap = block["topic_jaccard"]
        if style_gap.get("hi") is None:
            continue
        style_pass = style_gap["mean"] <= -0.05 and style_gap["hi"] < 0
        length_harm = length_gap.get("lo") is not None and length_gap["lo"] > 0.05
        topic_harm = topic_gap.get("hi") is not None and topic_gap["hi"] < -0.10
        copy_harm = (block["median_article_span"] or 0) >= 12 or (block["median_prompt_span"] or 0) >= 12
        if style_pass and not length_harm and not topic_harm and not copy_harm:
            winners.append(condition)
    winners.sort(key=lambda name: contrasts[name]["october_style"]["mean"])
    disagreement = {}
    for condition in conditions:
        cell = {"decisive": 0, "char_disagrees": 0, "rhetoric_disagrees": 0, "first200_disagrees": 0, "coherence_disagrees": 0}
        for group in by_id.values():
            if "A" not in group or condition not in group:
                continue
            october = group[condition]["metrics"]["october_style"] - group["A"]["metrics"]["october_style"]
            if abs(october) <= 0.05:
                continue
            cell["decisive"] += 1
            for key, bucket, higher_means_worse in (
                ("char_ngram_distance", "char_disagrees", True),
                ("rhetorical_l1", "rhetoric_disagrees", True),
                ("october_style_first_200", "first200_disagrees", True),
                ("local_coherence", "coherence_disagrees", False),
            ):
                left = group[condition]["metrics"].get(key)
                right = group["A"]["metrics"].get(key)
                if left is None or right is None:
                    continue
                delta = left - right
                other_says_condition_better = delta < -0.05 if higher_means_worse else delta > 0.05
                october_says_condition_better = october < -0.05
                if other_says_condition_better != october_says_condition_better and abs(delta) > 0.05:
                    cell[bucket] += 1
        disagreement[condition] = cell
    per_topic = []
    for topic_id, group in sorted(by_id.items()):
        base = group.get("A", {}).get("metrics", {})
        per_topic.append({
            "id": topic_id,
            "title": topics[topic_id]["title"],
            "A": {
                "words": base.get("words"),
                "october_style": base.get("october_style"),
                "october_style_first_200": base.get("october_style_first_200"),
                "stop_reason": group.get("A", {}).get("stop_reason"),
            },
            "deltas_minus_A": {
                condition: {
                    "words": None if group[condition]["metrics"].get("words") is None or base.get("words") is None else group[condition]["metrics"]["words"] - base["words"],
                    "october_style": None if group[condition]["metrics"].get("october_style") is None or base.get("october_style") is None else group[condition]["metrics"]["october_style"] - base["october_style"],
                    "october_style_first_200": None if group[condition]["metrics"].get("october_style_first_200") is None or base.get("october_style_first_200") is None else group[condition]["metrics"]["october_style_first_200"] - base["october_style_first_200"],
                    "stop_reason": group[condition].get("stop_reason"),
                    "words_abs": group[condition]["metrics"].get("words"),
                    "october_style_abs": group[condition]["metrics"].get("october_style"),
                }
                for condition in conditions
                if condition in group
            },
        })
    payload = {
        "split": split,
        "n_topics": len({row["id"] for row in scored}),
        "n_drafts": len(scored),
        "per_topic": per_topic,
        "contrasts_condition_minus_A": contrasts,
        "gate_passes": winners,
        "selected": winners[0] if winners else None,
        "disagreement": disagreement,
    }
    write_json(EXP / "metrics" / f"{split}_summary.json", payload)
    if split == "development":
        write_json(
            EXP / "metrics" / "confirm_plan.json",
            {
                "run": bool(winners),
                "condition": winners[0] if winners else None,
                "reason": "development gate passed" if winners else "no condition cleared the October style gate",
            },
        )
    print(json.dumps({"split": split, "drafts": len(scored), "topics": payload["n_topics"], "selected": payload["selected"], "passes": winners}))


if __name__ == "__main__":
    main()
