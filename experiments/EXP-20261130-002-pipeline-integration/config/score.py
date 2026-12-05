"""Score stored integration drafts. Does not generate and does not call Qwen."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLOSEOUT, continues_excerpt, read_jsonl
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.train_only_index import longest_shared_word_span
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)

ending_spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)
suite_spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")


def number_overlap(evidence: str, answer: str) -> float | None:
    numbers = set(NUMBER_RE.findall(evidence or ""))
    if not numbers:
        return None
    return sum(number in (answer or "") for number in numbers) / len(numbers)


def score_row(row: dict, style, perspective) -> dict:
    answer = row.get("answer") or ""
    title = row.get("title") or ""
    evidence = row.get("evidence_text") or ""
    label = ending.classify(answer)
    fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
    fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
    lower = answer.lower()
    return {
        "phase": row.get("phase"),
        "key": row.get("key"),
        "prompt_id": row.get("prompt_id"),
        "condition": row.get("condition"),
        "placement": row.get("placement"),
        "reused_from": row.get("reused_from"),
        "words": len(answer.split()),
        "prompt_tokens": row.get("prompt_tokens"),
        "generated_tokens": row.get("generated_tokens"),
        "total_tokens": (row.get("prompt_tokens") or 0) + (row.get("generated_tokens") or 0),
        "stop_reason": row.get("stop_reason"),
        "last_token_id": row.get("last_token_id"),
        "seconds": row.get("seconds"),
        "peak_allocated_mib": row.get("peak_allocated_mib"),
        "nvidia_used_mib": row.get("nvidia_used_mib"),
        "full_style": style_distance(answer, style),
        "fixed_200_style": fixed200,
        "fixed_400_style": fixed400,
        "perspective": style_distance(answer, perspective),
        "topic_coverage": suite.topic_coverage(title, answer) if title else None,
        "repetition": suite.repetition(answer),
        "ending_class": label,
        "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
        "sentence_final_mark": label == "sentence_final_mark",
        "citation_artifact": ("t.co/" in lower) or ("http://" in lower) or ("https://" in lower),
        "continues_excerpt": continues_excerpt(answer, evidence) if evidence else False,
        "longest_shared_word_span": longest_shared_word_span(answer, evidence) if evidence else 0,
        "copied_8_words": longest_shared_word_span(answer, evidence) >= 8 if evidence else False,
        "number_overlap": number_overlap(evidence, answer) if evidence else None,
        "answer_head": " ".join(answer.split()[:24]),
        "dropped_blocks": row.get("dropped_blocks"),
    }


def load_title_only_baseline() -> dict[str, dict]:
    scored = read_jsonl(CLOSEOUT / "metrics/scored.jsonl")
    baseline = {}
    for row in scored:
        if row.get("phase") == "smoke" and row.get("config") == "A":
            baseline[row["prompt_id"]] = row
        elif row.get("phase") == "panel" and row.get("config") == "A" and row["prompt_id"] not in baseline:
            baseline[row["prompt_id"]] = row
    return baseline


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = [row for row in read_jsonl(EXP / "raw/runs.jsonl") if row.get("answer") is not None and row.get("phase") != "identity"]
    scored = [score_row(row, style, perspective) for row in rows]
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    print(json.dumps({"scored": len(scored)}, indent=2))


if __name__ == "__main__":
    main()
