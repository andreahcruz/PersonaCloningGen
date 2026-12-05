"""October scores for the multitask endpoints. Confirmation rows are rejected."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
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
    "checkpoint_250", "original_dpo", "scale128_step256", "low_lr_step256",
    "blog_pass1", "blog_pass2", "multitask_pass1", "multitask_pass2",
)
METRICS = (
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "repetition", "source_8grams", "new_digit_count", "sentence_final",
    "citation_artifact", "hit_max_new_tokens",
)
COMPARISONS = (
    ("multitask_pass2", "checkpoint_250"),
    ("multitask_pass2", "original_dpo"),
    ("multitask_pass2", "blog_pass1"),
    ("multitask_pass2", "blog_pass2"),
    ("multitask_pass2", "low_lr_step256"),
    ("multitask_pass2", "scale128_step256"),
    ("multitask_pass1", "checkpoint_250"),
    ("multitask_pass1", "original_dpo"),
    ("multitask_pass1", "blog_pass1"),
    ("multitask_pass1", "blog_pass2"),
    ("multitask_pass1", "low_lr_step256"),
    ("multitask_pass1", "scale128_step256"),
    ("multitask_pass2", "multitask_pass1"),
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def as_float(value):
    return float(value) if isinstance(value, bool) else value


def paired(by, ids, left, right, metric):
    diffs = []
    for prompt_id in ids:
        left_row, right_row = by.get((left, prompt_id)), by.get((right, prompt_id))
        if left_row and right_row and left_row.get(metric) is not None and right_row.get(metric) is not None:
            diffs.append(as_float(left_row[metric]) - as_float(right_row[metric]))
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
        if draft["arm"] not in ARMS:
            continue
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
            "stratum": draft.get("stratum"), "words": len(answer.split()) if answer else 0,
            "sentence_final": final, "full_style": full, "fixed_200_style": fixed200,
            "fixed_400_style": fixed400, "perspective": persp, "topic_coverage": topic,
            "repetition": repeat, "source_8grams": overlap, "citation_artifact": artifact if answer else None,
            "new_digit_count": new_digits, "hit_max_new_tokens": draft.get("hit_max_new_tokens"),
            "stop_reason": draft.get("stop_reason"),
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
        means[arm]["sentence_final_n"] = sum(row["sentence_final"] is True for row in items)
        means[arm]["cap_n"] = sum(bool(row["hit_max_new_tokens"]) for row in items)
        means[arm]["end_of_turn_n"] = sum(row.get("stop_reason") == "end_of_turn" for row in items)
    report = {f"{left}_minus_{right}": {metric: paired(by, ids, left, right, metric) for metric in METRICS} for left, right in COMPARISONS}
    (EXP / "metrics" / "paired.json").write_text(json.dumps({"panel": "development", "means": means, "paired": report}, indent=2) + "\n", encoding="utf-8")
    print("scored", len(scored), flush=True)
    for arm in ("multitask_pass1", "multitask_pass2"):
        row = means[arm]
        print(arm, "style", round(row["full_style"], 4), "p200", round(row["fixed_200_style"], 4), "p400", round(row["fixed_400_style"], 4),
              "persp", round(row["perspective"], 4), "topic", round(row["topic_coverage"], 4), "words", round(row["words"], 1),
              "cite", round(row["citation_artifact"], 3), "src", round(row["source_8grams"], 3), "digits", round(row["new_digit_count"], 2),
              "rep", round(row["repetition"], 5), "final", row["sentence_final_n"], "cap", row["cap_n"], "eot", row["end_of_turn_n"], flush=True)
    for key in report:
        item = report[key]
        for metric in ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "citation_artifact", "source_8grams", "new_digit_count", "sentence_final", "hit_max_new_tokens", "repetition"):
            row = item[metric]
            print(key, metric, row.get("n"), round(row["mean_diff"], 4), round(row["ci_low"], 4), round(row["ci_high"], 4), flush=True)


if __name__ == "__main__":
    main()
