"""Score development drafts with the existing October evaluators."""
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


def main() -> None:
    topics = [row for row in read_jsonl(TOPICS) if row["stage"] == "development" and row["condition"] == "p0"]
    drafts = [row for row in read_jsonl(EXP / "PAIRED_GENERATIONS.jsonl") if row.get("stage") == "development" and row.get("answer")]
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
        flags = suite.citation_flags(answer)
        source_lower = source.lower()
        artifact = (
            ("t.co/" in answer.lower() and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer.lower() and "pic.twitter.com" not in source_lower)
            or (("http://" in answer.lower() or "https://" in answer.lower()) and ("http://" not in source_lower and "https://" not in source_lower))
        )
        fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
        words = len(answer.split())
        scored.append({
            "arm": draft["arm"],
            "stage": "development",
            "prompt_id": draft["prompt_id"],
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": words,
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style),
            "fixed_200_style": fixed200,
            "perspective": style_distance(answer, perspective),
            "topic_coverage": suite.topic_coverage(draft.get("title") or "", answer),
            "repetition": suite.repetition(answer),
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
            "citation_artifact": bool(artifact),
            "citation_flags": flags,
            "writing_quality": writing_quality_unavailable("judge_not_run"),
        })
    (EXP / "metrics" / "development_scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    metrics = (
        "full_style", "fixed_200_style", "perspective", "topic_coverage",
        "repetition", "source_8grams", "words", "tokens",
    )
    contrasts = []

    def add(left: str, right: str) -> None:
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
            ("citation_rate", lambda row: 1.0 if row["citation_artifact"] else 0.0),
        ):
            diffs = []
            for topic in topics:
                a = by.get((left, topic["prompt_id"]))
                b = by.get((right, topic["prompt_id"]))
                if not a or not b:
                    continue
                diffs.append(getter(b) - getter(a))
            if len(diffs) < 5:
                continue
            contrasts.append({"left": left, "right": right, "metric": name, "available": True, **summarize_paired(diffs, seed=298)})

    for right in ("prefix", "noprefix"):
        add("checkpoint_250", right)
    add("noprefix", "prefix")
    means = {}
    for arm in ("checkpoint_250", "prefix", "noprefix"):
        rows = [row for row in scored if row["arm"] == arm]
        means[arm] = {
            "n": len(rows),
            "full_style": None if not rows else sum(row["full_style"] for row in rows) / len(rows),
            "fixed_200_style": None if not rows else sum(row["fixed_200_style"] for row in rows if row["fixed_200_style"] is not None) / max(1, sum(row["fixed_200_style"] is not None for row in rows)),
            "perspective": None if not rows else sum(row["perspective"] for row in rows) / len(rows),
            "topic_coverage": None if not rows else sum(row["topic_coverage"] for row in rows) / len(rows),
            "words": None if not rows else sum(row["words"] for row in rows) / len(rows),
            "sentence_final_rate": None if not rows else sum(1.0 if row["sentence_final"] else 0.0 for row in rows) / len(rows),
            "citation_rate": None if not rows else sum(1.0 if row["citation_artifact"] else 0.0 for row in rows) / len(rows),
            "source_8grams": None if not rows else sum(row["source_8grams"] for row in rows) / len(rows),
        }

    def decide(right: str) -> dict:
        found = {
            row["metric"]: row
            for row in contrasts
            if row["left"] == "checkpoint_250" and row["right"] == right and row.get("available")
        }
        style = found["full_style"]
        first = found["fixed_200_style"]
        reasons = []
        if not (style["mean_diff"] <= -0.05 and style["ci_high"] < 0):
            reasons.append("full_style")
        if found["perspective"]["mean_diff"] > 0.05:
            reasons.append("perspective")
        if first["ci_low"] > 0.05:
            reasons.append("fixed_200_style")
        if found["topic_coverage"]["mean_diff"] < -0.05:
            reasons.append("topic_coverage")
        if found["citation_rate"]["mean_diff"] > 0.10:
            reasons.append("citation_rate")
        if found["sentence_final_rate"]["mean_diff"] < -0.15:
            reasons.append("sentence_final_rate")
        if found["source_8grams"]["mean_diff"] > 0.10:
            reasons.append("source_8grams")
        return {"arm": right, "advances": not reasons, "failed_checks": reasons}

    payload = {
        "stage": "development",
        "n_drafts": len(scored),
        "reference_blogs": len(blogs),
        "means": means,
        "selection": [decide("prefix"), decide("noprefix")],
        "contrasts": contrasts,
        "writing_quality": "unavailable: judge_not_run",
        "confirmation": "not_run",
    }
    (EXP / "metrics" / "development_contrasts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"drafts": len(scored), "selection": payload["selection"], "means": means}, indent=2))


if __name__ == "__main__":
    main()
