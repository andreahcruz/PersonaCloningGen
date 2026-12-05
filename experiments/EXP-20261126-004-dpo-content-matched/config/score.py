"""Score the content-matched development generations. Does not train or open confirmation rows."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)

from eval_tools.bootstrap_ci import summarize_paired
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
DIGIT_RE = re.compile(r"\d+")
ARMS = (
    "checkpoint_250", "original_dpo", "replay_step12", "replay_step24",
    "content_step12", "content_step24",
)
METRICS = (
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "repetition", "source_8grams", "new_digit_count", "sentence_final",
    "citation_artifact", "hit_max_new_tokens",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def as_float(value):
    return float(value) if isinstance(value, bool) else value


def paired(by: dict, ids: list[str], left: str, right: str, metric: str) -> dict:
    diffs = []
    for prompt_id in ids:
        a = by.get((left, prompt_id))
        b = by.get((right, prompt_id))
        if a and b and a.get(metric) is not None and b.get(metric) is not None:
            diffs.append(as_float(a[metric]) - as_float(b[metric]))
    return summarize_paired(diffs, seed=298)


def main() -> None:
    drafts = read_jsonl(EXP / "raw" / "generations.jsonl")
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    scored = []
    for draft in drafts:
        if str(draft["prompt_id"]).startswith("confirmation"):
            raise SystemExit("a confirmation row was present")
        answer = draft.get("answer") or ""
        source = cleaned[line_of[draft["source_id"]]].get("content") or ""
        source_lower, answer_lower = source.lower(), answer.lower()
        artifact = bool(answer) and (
            ("t.co/" in answer_lower and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer_lower and "pic.twitter.com" not in source_lower)
            or (("http://" in answer_lower or "https://" in answer_lower) and "http://" not in source_lower and "https://" not in source_lower)
        )
        if answer:
            fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
            fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
            title_digits = set(DIGIT_RE.findall(draft["title"].replace(",", "")))
            new_digits = len(set(DIGIT_RE.findall(answer.replace(",", ""))) - title_digits)
            full, persp = style_distance(answer, style), style_distance(answer, perspective)
            topic, repeat = suite.topic_coverage(draft["title"], answer), suite.repetition(answer)
            overlap, final = len(suite.grams(answer) & suite.grams(source)), bool(sentence_final(answer))
        else:
            fixed200 = fixed400 = full = persp = topic = repeat = overlap = new_digits = final = None
        scored.append({
            "arm": draft["arm"], "prompt_id": draft["prompt_id"], "source_id": draft["source_id"],
            "stratum": draft["stratum"], "incomplete": not bool(answer),
            "words": len(answer.split()) if answer else 0, "sentence_final": final,
            "full_style": full, "fixed_200_style": fixed200, "fixed_400_style": fixed400,
            "perspective": persp, "topic_coverage": topic, "repetition": repeat,
            "source_8grams": overlap, "citation_artifact": artifact if answer else None,
            "new_digit_count": new_digits, "hit_max_new_tokens": draft.get("hit_max_new_tokens"),
            "hit_eos": draft.get("hit_eos"), "stop_reason": draft.get("stop_reason"),
        })
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    ids = [f"development:{index:02d}" for index in range(24)]
    for arm in ARMS:
        missing = [prompt_id for prompt_id in ids if (arm, prompt_id) not in by]
        if missing:
            raise SystemExit(f"{arm} missing {missing[:3]}")
    means = {}
    for arm in ARMS:
        items = [by[(arm, prompt_id)] for prompt_id in ids]
        means[arm] = {metric: mean([as_float(row[metric]) for row in items if row.get(metric) is not None]) for metric in METRICS}
        means[arm]["fixed_200_n"] = sum(row["fixed_200_style"] is not None for row in items)
        means[arm]["fixed_400_n"] = sum(row["fixed_400_style"] is not None for row in items)
        means[arm]["incomplete"] = sum(row["incomplete"] for row in items)
        means[arm]["cap_n"] = sum(row["hit_max_new_tokens"] is not None for row in items)
    report = {}
    for arm in ARMS:
        if arm == "checkpoint_250":
            continue
        report[f"{arm}_minus_checkpoint_250"] = {metric: paired(by, ids, arm, "checkpoint_250", metric) for metric in METRICS}
        if arm != "original_dpo":
            report[f"{arm}_minus_original_dpo"] = {metric: paired(by, ids, arm, "original_dpo", metric) for metric in METRICS}
    payload = {"panel": "development", "means": means, "paired": report}
    (EXP / "metrics" / "paired.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("scored", len(scored), flush=True)


if __name__ == "__main__":
    main()
