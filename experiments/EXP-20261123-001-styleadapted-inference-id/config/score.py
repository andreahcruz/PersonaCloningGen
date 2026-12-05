"""Score the frozen identifier diagnostic with the existing October evaluators."""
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

from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402
from eval_tools.voice_fixed import fixed_length_distance  # noqa: E402
from host_finetune.relabel_continuations import sentence_final  # noqa: E402
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)
from host_finetune.writing_quality import writing_quality_unavailable  # noqa: E402

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def behavior(answer: str, coverage: float) -> str:
    head = " ".join(answer.split())[:80].casefold()
    if head.startswith("blog post written by"):
        return "continues_prefix"
    if coverage < 0.20:
        return "misses_topic"
    if len(answer.split()) >= 40:
        return "begins_article"
    return "short_or_empty"


def main() -> None:
    topics = [row for row in read_jsonl(TOPICS) if row["stage"] == "development" and row["condition"] == "p0"]
    drafts = [row for row in read_jsonl(EXP / "GENERATIONS.jsonl") if row.get("answer")]
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    bodies = {topic["id"]: cleaned[line_of[topic["id"]]].get("content") or "" for topic in topics}
    scored = []
    for draft in drafts:
        answer = draft["answer"]
        source = bodies[draft["source_id"]]
        fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
        coverage = suite.topic_coverage(draft.get("title") or "", answer)
        words = len(answer.split())
        scored.append({
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": words,
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style),
            "fixed_200_style": fixed200,
            "perspective": style_distance(answer, perspective),
            "topic_coverage": coverage,
            "continuation_behavior": behavior(answer, coverage) if draft["arm"] == "prefix_continuation" else None,
            "writing_quality": writing_quality_unavailable("judge_not_run"),
        })
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    metrics = ("full_style", "fixed_200_style", "perspective", "topic_coverage", "words", "tokens")
    pairs = (
        ("title_prompt", "identifier_instruction"),
        ("title_prompt", "prefix_continuation"),
        ("noprefix_identifier", "identifier_instruction"),
        ("checkpoint_identifier", "identifier_instruction"),
        ("checkpoint_identifier", "prefix_continuation"),
        ("checkpoint_title", "checkpoint_identifier"),
        ("noprefix_title", "noprefix_identifier"),
        ("checkpoint_identifier", "noprefix_identifier"),
    )
    contrasts = []
    for left, right in pairs:
        for metric in metrics:
            diffs = []
            for topic in topics:
                a = by.get((left, topic["prompt_id"]))
                b = by.get((right, topic["prompt_id"]))
                if not a or not b or a.get(metric) is None or b.get(metric) is None:
                    continue
                diffs.append(b[metric] - a[metric])
            if len(diffs) < 5:
                contrasts.append({"left": left, "right": right, "metric": metric, "available": False, "n": len(diffs)})
                continue
            contrasts.append({"left": left, "right": right, "metric": metric, "available": True, **summarize_paired(diffs, seed=298)})
        for name, getter in (
            ("sentence_final_rate", lambda row: 1.0 if row["sentence_final"] else 0.0),
            ("eos_rate", lambda row: 1.0 if row["stop_reason"] == "eos" else 0.0),
        ):
            diffs = []
            for topic in topics:
                a = by.get((left, topic["prompt_id"]))
                b = by.get((right, topic["prompt_id"]))
                if not a or not b:
                    continue
                diffs.append(getter(b) - getter(a))
            if len(diffs) >= 5:
                contrasts.append({"left": left, "right": right, "metric": name, "available": True, **summarize_paired(diffs, seed=298)})
    means = {}
    for arm in sorted({row["arm"] for row in scored}):
        rows = [row for row in scored if row["arm"] == arm]
        fixed_rows = [row["fixed_200_style"] for row in rows if row["fixed_200_style"] is not None]
        means[arm] = {
            "n": len(rows),
            "fixed_200_n": len(fixed_rows),
            "full_style": sum(row["full_style"] for row in rows) / len(rows),
            "fixed_200_style": sum(fixed_rows) / len(fixed_rows),
            "perspective": sum(row["perspective"] for row in rows) / len(rows),
            "topic_coverage": sum(row["topic_coverage"] for row in rows) / len(rows),
            "words": sum(row["words"] for row in rows) / len(rows),
            "sentence_final_rate": sum(1.0 if row["sentence_final"] else 0.0 for row in rows) / len(rows),
            "eos": sum(1 for row in rows if row["stop_reason"] == "eos"),
            "length_stop": sum(1 for row in rows if row["stop_reason"] == "length"),
        }
    labels = {}
    for row in scored:
        if row["continuation_behavior"]:
            labels[row["continuation_behavior"]] = labels.get(row["continuation_behavior"], 0) + 1
    payload = {
        "diagnostic_only": True,
        "promotion": "not_allowed",
        "n_drafts": len(scored),
        "means": means,
        "continuation_labels": labels,
        "contrasts": contrasts,
    }
    (EXP / "metrics" / "contrasts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"drafts": len(scored), "means": means, "continuation_labels": labels}, indent=2))


if __name__ == "__main__":
    main()
