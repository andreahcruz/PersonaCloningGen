"""Score the finished confirmation generations. Does not generate or train."""
from __future__ import annotations

import importlib.util
import json
import math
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
PRIOR = {
    "blog:1186", "blog:1373", "blog:1402", "blog:1423", "blog:1436", "blog:1438",
    "blog:1473", "blog:1569", "blog:1613", "blog:167", "blog:1689", "blog:169",
}
PRIMARY = ("full_style", "fixed_200_style", "perspective")
SECONDARY = (
    "fixed_400_style", "topic_coverage", "words", "repetition", "source_8grams",
    "new_digit_count", "sentence_final", "citation_artifact",
)
METRICS = PRIMARY + ("fixed_400_style", "topic_coverage", "words", "repetition", "source_8grams", "new_digit_count")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def pearson(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 3:
        return None
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in pairs)
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def paired(by: dict, ids: list[str], left: str, right: str, metric: str) -> dict:
    diffs = []
    for prompt_id in ids:
        a = by.get((left, prompt_id))
        b = by.get((right, prompt_id))
        if a and b and a.get(metric) is not None and b.get(metric) is not None:
            diffs.append(a[metric] - b[metric])
    return summarize_paired(diffs, seed=298)


def main() -> None:
    drafts = read_jsonl(EXP / "raw" / "generations.jsonl")
    if len(drafts) != 72:
        raise SystemExit(f"expected 72 generations, found {len(drafts)}")
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    scored = []
    for draft in drafts:
        answer = draft.get("answer") or ""
        source = cleaned[line_of[draft["source_id"]]].get("content") or ""
        source_lower = source.lower()
        answer_lower = answer.lower()
        artifact = bool(answer) and (
            ("t.co/" in answer_lower and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer_lower and "pic.twitter.com" not in source_lower)
            or (("http://" in answer_lower or "https://" in answer_lower) and "http://" not in source_lower and "https://" not in source_lower)
        )
        if answer:
            fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
            fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
            full = style_distance(answer, style)
            persp = style_distance(answer, perspective)
            topic = suite.topic_coverage(draft["title"], answer)
            repeat = suite.repetition(answer)
            overlap = len(suite.grams(answer) & suite.grams(source))
            title_digits = set(DIGIT_RE.findall(draft["title"].replace(",", "")))
            new_digits = len(set(DIGIT_RE.findall(answer.replace(",", ""))) - title_digits)
            final = bool(sentence_final(answer))
        else:
            fixed200 = fixed400 = full = persp = topic = repeat = overlap = new_digits = None
            final = None
        scored.append({
            "arm": draft["arm"],
            "prompt_id": draft["prompt_id"],
            "source_id": draft["source_id"],
            "group_id": draft["group_id"],
            "stratum": draft["stratum"],
            "prior_checkpoint250_generation": draft["source_id"] in PRIOR,
            "incomplete": not bool(answer),
            "words": len(answer.split()) if answer else 0,
            "sentence_final": final,
            "full_style": full,
            "fixed_200_style": fixed200,
            "fixed_400_style": fixed400,
            "perspective": persp,
            "topic_coverage": topic,
            "repetition": repeat,
            "source_8grams": overlap,
            "citation_artifact": artifact if answer else None,
            "new_digit_count": new_digits,
            "latency_seconds": draft.get("latency_seconds"),
            "generated_tokens": draft.get("generated_tokens"),
            "hit_max_new_tokens": draft.get("hit_max_new_tokens"),
        })
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    by = {(row["arm"], row["prompt_id"]): row for row in scored}
    ids = [row["prompt_id"] for row in scored if row["arm"] == "dpo"]
    if len(ids) != 24 or len({row["prompt_id"] for row in scored}) != 24:
        raise SystemExit("prompt coverage is not 24 by 3")
    report = {}
    for left, right in (("dpo", "checkpoint_250"), ("checkpoint_250", "base"), ("dpo", "base")):
        report[f"{left}_minus_{right}"] = {metric: paired(by, ids, left, right, metric) for metric in METRICS}
    means = {}
    for arm in ("base", "checkpoint_250", "dpo"):
        items = [row for row in scored if row["arm"] == arm]
        means[arm] = {"n": len(items), "incomplete": sum(row["incomplete"] for row in items)}
        for metric in (*METRICS, "sentence_final", "citation_artifact", "latency_seconds"):
            means[arm][metric] = mean([row[metric] for row in items if row.get(metric) is not None])
        means[arm]["fixed_200_n"] = sum(row["fixed_200_style"] is not None for row in items)
        means[arm]["fixed_400_n"] = sum(row["fixed_400_style"] is not None for row in items)
    subgroups = {}
    for name, chosen in (
        ("conventional", [row["prompt_id"] for row in scored if row["arm"] == "dpo" and row["stratum"] == "conventional"]),
        ("dear_saastr", [row["prompt_id"] for row in scored if row["arm"] == "dpo" and row["stratum"] == "dear_saastr"]),
        ("prior_checkpoint250_generation", [row["prompt_id"] for row in scored if row["arm"] == "dpo" and row["prior_checkpoint250_generation"]]),
        ("no_prior_checkpoint250_generation", [row["prompt_id"] for row in scored if row["arm"] == "dpo" and not row["prior_checkpoint250_generation"]]),
    ):
        subgroups[name] = {
            "n": len(chosen),
            "dpo_minus_checkpoint_250": {metric: paired(by, chosen, "dpo", "checkpoint_250", metric) for metric in METRICS},
        }
    length_pairs = []
    for prompt_id in ids:
        dpo = by[("dpo", prompt_id)]
        ckpt = by[("checkpoint_250", prompt_id)]
        if dpo["full_style"] is None or ckpt["full_style"] is None:
            continue
        length_pairs.append((dpo["words"] - ckpt["words"], dpo["full_style"] - ckpt["full_style"]))
    length = {
        "eligible_full": report["dpo_minus_checkpoint_250"]["full_style"]["n"],
        "eligible_fixed_200": report["dpo_minus_checkpoint_250"]["fixed_200_style"]["n"],
        "eligible_fixed_400": report["dpo_minus_checkpoint_250"]["fixed_400_style"]["n"],
        "word_diff": report["dpo_minus_checkpoint_250"]["words"],
        "full_style_diff": report["dpo_minus_checkpoint_250"]["full_style"],
        "fixed_200_diff": report["dpo_minus_checkpoint_250"]["fixed_200_style"],
        "fixed_400_diff": report["dpo_minus_checkpoint_250"]["fixed_400_style"],
        "descriptive_pearson_word_diff_vs_full_style_diff": pearson(length_pairs),
        "note": "A fixed-length interval that includes zero does not show that a full-article difference is caused by length.",
    }
    payload = {"means": means, "paired": report, "subgroups": subgroups, "length": length}
    (EXP / "metrics" / "paired.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (EXP / "PAIRED_COMPARISONS.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arms": {arm: {"full_style": means[arm]["full_style"], "perspective": means[arm]["perspective"], "words": means[arm]["words"]} for arm in means}}, indent=2))


if __name__ == "__main__":
    main()
