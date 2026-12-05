"""Score title-only drafts with the existing evaluators. Does not edit them."""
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
    stage = sys.argv[1]
    topics = [row for row in read_jsonl(TOPICS) if row["stage"] == stage]
    drafts = [row for row in read_jsonl(EXP / "PAIRED_GENERATIONS.jsonl") if row.get("stage") == stage and row.get("answer")]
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
        fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
        words = len(answer.split())
        scored.append({
            "arm": draft["arm"],
            "stage": stage,
            "prompt_id": draft["prompt_id"],
            "stratum": draft["stratum"],
            "stop_reason": draft.get("stop_reason"),
            "tokens": draft.get("generated_tokens_including_stop"),
            "words": words,
            "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style),
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400 if words >= 400 else None,
            "perspective": style_distance(answer, perspective),
            "topic_coverage": suite.topic_coverage(draft.get("title") or "", answer),
            "repetition": suite.repetition(answer),
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
            "citation_artifact": bool(artifact),
            "citation_flags": flags,
            "writing_quality": writing_quality_unavailable("judge_not_run"),
        })
    out = EXP / "metrics" / f"{stage}_scored.jsonl"
    out.write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    metrics = (
        "full_style", "fixed_200_style", "fixed_400_style", "perspective",
        "topic_coverage", "repetition", "source_8grams", "words", "tokens",
    )
    contrasts = []

    def add(left: str, right: str, stratum: str | None) -> None:
        pool = [topic for topic in topics if stratum is None or topic["stratum"] == stratum]
        for metric in metrics:
            diffs = []
            for topic in pool:
                a = by.get((left, topic["prompt_id"]))
                b = by.get((right, topic["prompt_id"]))
                if not a or not b or a.get(metric) is None or b.get(metric) is None:
                    continue
                diffs.append(b[metric] - a[metric])
            if len(diffs) < 5:
                contrasts.append({"left": left, "right": right, "metric": metric, "stratum": stratum or "all", "available": False, "n": len(diffs)})
                continue
            contrasts.append({"left": left, "right": right, "metric": metric, "stratum": stratum or "all", "available": True, **summarize_paired(diffs, seed=298)})
        for name, getter in (
            ("sentence_final_rate", lambda row: 1.0 if row["sentence_final"] else 0.0),
            ("citation_rate", lambda row: 1.0 if row["citation_artifact"] else 0.0),
        ):
            diffs = []
            for topic in pool:
                a = by.get((left, topic["prompt_id"]))
                b = by.get((right, topic["prompt_id"]))
                if not a or not b:
                    continue
                diffs.append(getter(b) - getter(a))
            if len(diffs) < 5:
                continue
            contrasts.append({"left": left, "right": right, "metric": name, "stratum": stratum or "all", "available": True, **summarize_paired(diffs, seed=298)})

    arms = sorted({row["arm"] for row in scored if row["arm"] != "checkpoint_250"})
    for arm in arms:
        for stratum in (None, "dear_saastr", "conventional"):
            add("checkpoint_250", arm, stratum)
    if "title" in arms and "content" in arms:
        for stratum in (None, "dear_saastr", "conventional"):
            add("title", "content", stratum)
    payload = {"stage": stage, "n_drafts": len(scored), "reference_blogs": len(blogs), "contrasts": contrasts, "writing_quality": "unavailable: judge_not_run"}
    (EXP / "metrics" / f"{stage}_contrasts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"stage": stage, "drafts": len(scored), "contrasts": len(contrasts)}))


if __name__ == "__main__":
    main()
