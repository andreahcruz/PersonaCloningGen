"""Calibrate completion-assessment.v1 and rescore DEC-043 drafts.

Does not edit EXP-20261201-007 metrics. The punctuation rule stays in that run.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import EVALUATOR_VERSION, assess
from host_finetune.medium_guidance import validate_output

EXP = Path(__file__).resolve().parents[1]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
GEN = ROOT / "experiments/EXP-20261201-007-writing-selection/raw/generations.jsonl"
SEED = 2986950


def positive_kind(text: str) -> str | None:
    raw = (text or "").rstrip()
    if raw.endswith(")") and any(mark in raw.splitlines()[-1].casefold() for mark in ("note", "classic", "updated")):
        return "parenthetical_note"
    if raw.endswith((".", "!", "?")):
        return "terminal"
    if raw.endswith(("”", '"')) and ("“" in raw or '"' in raw):
        return "closed_quote"
    return None


def corrupt(text: str, kind: str, rng: random.Random) -> str:
    words = (text or "").split()
    if kind == "early_cut":
        # Drop the final token so a cut cannot land on a sentence period.
        head = words[: max(12, len(words) // 4)]
        return " ".join(head[:-1]).rstrip(".!?")
    if kind == "dangling":
        return " ".join(words[:120]) + " and"
    if kind == "colon":
        return " ".join(words[:120]) + " The recording from that session is here:"
    if kind == "mid_sentence":
        head = words[:100]
        return " ".join(head[:-4]).rstrip(".!?")
    raise KeyError(kind)


def old_blog_complete(row: dict) -> bool:
    answer = row.get("answer") or ""
    validation = validate_output("blog", answer, hit_ceiling=bool(row.get("hit_ceiling")))
    return (
        row.get("stop_reason") == "eos"
        and validation["terminal_punctuation"]
        and not validation["dangling_ending"]
        and not row.get("hit_ceiling")
        and validation["words"] >= 120
    )


def main() -> None:
    rng = random.Random(SEED)
    blogs = []
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "persona" and row.get("medium") == "blog" and row.get("output"):
            blogs.append(row["output"])
    claimed = []
    corpus_closing = Counter()
    for text in blogs:
        kind = positive_kind(text)
        scored = assess("blog", text, stop_reason="corpus")
        corpus_closing[scored["closing_class"]] += 1
        if kind and len(text.split()) >= 80:
            claimed.append((kind, text, scored["finished"], scored["reason"]))
    false_negatives = [item for item in claimed if not item[2]]
    by_kind = Counter(item[0] for item in claimed)
    fn_by_kind = Counter(item[0] for item in false_negatives)
    fn_reasons = Counter(item[3] for item in false_negatives)
    corruptions = []
    sample = claimed[:]
    rng.shuffle(sample)
    sample = sample[:200]
    for kind, text, _finished, _reason in sample:
        for name in ("early_cut", "dangling", "colon", "mid_sentence"):
            altered = corrupt(text, name, rng)
            scored = assess("blog", altered, stop_reason="corpus")
            corruptions.append({"source": kind, "corruption": name, "finished": scored["finished"], "reason": scored["reason"]})
    false_positives = [row for row in corruptions if row["finished"]]
    generations = []
    for line in GEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scored = assess(
            row["medium"],
            row.get("answer") or "",
            stop_reason=row.get("stop_reason") or "other",
            hit_ceiling=bool(row.get("hit_ceiling")),
        )
        generations.append({
            "adapter": row["adapter"],
            "key": row["key"],
            "arm": row["arm"],
            "medium": row["medium"],
            "panel": row["panel"],
            "old_punctuation_complete": old_blog_complete(row) if row["medium"] == "blog" and row["arm"] == "A" else None,
            **scored,
        })
    blogs_a = [row for row in generations if row["medium"] == "blog" and row["arm"] == "A"]
    summary = {}
    for row in blogs_a:
        bucket = summary.setdefault(row["adapter"], {"n": 0, "old_punctuation_complete": 0, "finished": 0, "eos": 0, "ceiling": 0})
        bucket["n"] += 1
        bucket["old_punctuation_complete"] += int(bool(row["old_punctuation_complete"]))
        bucket["finished"] += int(row["finished"])
        bucket["eos"] += int(row["natural_eos"])
        bucket["ceiling"] += int(row["hit_ceiling"])
    report = {
        "evaluator": EVALUATOR_VERSION,
        "authentic_blogs": len(blogs),
        "claimed_positive": len(claimed),
        "claimed_by_kind": dict(by_kind),
        "false_negatives": len(false_negatives),
        "false_negative_rate": round(len(false_negatives) / max(1, len(claimed)), 4),
        "false_negatives_by_kind": dict(fn_by_kind),
        "false_negative_reasons": dict(fn_reasons),
        "positive_floor": "at least 80 words, so a short authentic post is not counted as a miss",
        "corpus_closing_class": dict(corpus_closing),
        "corruptions": len(corruptions),
        "false_positives": len(false_positives),
        "false_positive_rate": round(len(false_positives) / max(1, len(corruptions)), 4),
        "false_positives_by_corruption": dict(Counter(row["corruption"] for row in false_positives)),
        "dec043_blog_arm_a": summary,
        "historical_punctuation_rule": {
            "used_in": [
                "experiments/EXP-20261201-007-writing-selection/config/score.py completed flag",
                "experiments/EXP-20261201-007-writing-selection/config/gates.json ordinary_blog.completed_requires",
            ],
            "not_used_to_select_step_120": "EXP-20261201-006 ranked checkpoints by plain-blog style under a 768-token ceiling. DEC-042 did not use the punctuation rule.",
            "not_used_for_dpo_pairs": "No preference builder in the repository references terminal_punctuation. The failed Qwen judge is a separate system.",
            "effect": "DEC-043 refused continuation because the punctuation rule marked one of five EOS blogs complete on each side. Those metrics are unchanged in EXP-20261201-007.",
        },
    }
    metrics = EXP / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "completion_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (metrics / "dec043_rescored.json").write_text(json.dumps(generations, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
