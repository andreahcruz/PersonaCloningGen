"""Score the independent panel by family. Does not regenerate drafts."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "blog_score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
ending_spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)

from eval_tools.bootstrap_ci import summarize_paired
from eval_tools.voice_fixed import fixed_length_distance
from host_finetune.relabel_continuations import sentence_final
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)

LEDGER = Path(r"D:\hf-models\quarantine\lemkin-independent\fetch_ledger.jsonl")
ARMS = ("checkpoint_250", "original_dpo", "blog_pass1", "multitask_pass2")
METRICS = (
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "repetition", "source_8grams", "new_digit_count", "sentence_final",
    "citation_artifact", "hit_max_new_tokens", "high_confidence_incomplete",
)
DIGIT_RE = re.compile(r"\d+")
COMPARISONS = (
    ("original_dpo", "checkpoint_250"),
    ("blog_pass1", "checkpoint_250"),
    ("multitask_pass2", "checkpoint_250"),
    ("original_dpo", "blog_pass1"),
    ("original_dpo", "multitask_pass2"),
    ("blog_pass1", "multitask_pass2"),
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main() -> None:
    drafts = read_jsonl(EXP / "raw/generations.jsonl")
    expected = 64 * 2 * len(ARMS)
    if len(drafts) != expected:
        raise SystemExit(f"expected {expected} drafts, found {len(drafts)}")
    sources = {}
    for row in read_jsonl(LEDGER):
        if row.get("url"):
            sources[row["url"]] = row.get("text") or ""
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    scored = []
    for draft in drafts:
        answer = draft.get("answer") or ""
        source = sources[draft["url"]]
        label = ending.classify(answer)
        source_lower, answer_lower = source.lower(), answer.lower()
        artifact = bool(answer) and (
            ("t.co/" in answer_lower and "t.co/" not in source_lower)
            or ("pic.twitter.com" in answer_lower and "pic.twitter.com" not in source_lower)
            or (("http://" in answer_lower or "https://" in answer_lower) and "http://" not in source_lower and "https://" not in source_lower)
        )
        fixed200, _ = fixed_length_distance(answer, 200, lambda text: style_distance(text, style))
        fixed400, _ = fixed_length_distance(answer, 400, lambda text: style_distance(text, style))
        title_digits = set(DIGIT_RE.findall(draft["title"].replace(",", "")))
        scored.append({
            "arm": draft["arm"], "panel_index": draft["panel_index"], "seed": draft["seed"],
            "words": len(answer.split()), "sentence_final": bool(sentence_final(answer)),
            "full_style": style_distance(answer, style), "fixed_200_style": fixed200,
            "fixed_400_style": fixed400, "perspective": style_distance(answer, perspective),
            "topic_coverage": suite.topic_coverage(draft["title"], answer),
            "repetition": suite.repetition(answer),
            "source_8grams": len(suite.grams(answer) & suite.grams(source)),
            "citation_artifact": artifact, "new_digit_count": len(set(DIGIT_RE.findall(answer.replace(",", ""))) - title_digits),
            "hit_max_new_tokens": bool(draft.get("hit_max_new_tokens")),
            "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
            "ending_class": label, "stop_reason": draft.get("stop_reason"),
        })
    (EXP / "metrics/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    families = {}
    for row in scored:
        families.setdefault((row["arm"], row["panel_index"]), []).append(row)
    for key, rows in families.items():
        if len(rows) != 2:
            raise SystemExit(f"{key} has {len(rows)} seeds")
    family_means = {}
    variability = {arm: {"full_style": [], "perspective": []} for arm in ARMS}
    for (arm, index), rows in families.items():
        family_means[(arm, index)] = {metric: mean([row[metric] for row in rows]) for metric in METRICS}
        by_seed = sorted(rows, key=lambda row: row["seed"])
        variability[arm]["full_style"].append(abs(by_seed[0]["full_style"] - by_seed[1]["full_style"]))
        variability[arm]["perspective"].append(abs(by_seed[0]["perspective"] - by_seed[1]["perspective"]))
    report = {}
    for left, right in COMPARISONS:
        report[f"{left}_minus_{right}"] = {}
        for metric in METRICS:
            diffs = []
            for index in range(64):
                left_value = family_means[(left, index)][metric]
                right_value = family_means[(right, index)][metric]
                if left_value is not None and right_value is not None:
                    diffs.append(left_value - right_value)
            report[f"{left}_minus_{right}"][metric] = summarize_paired(diffs, seed=298)
    means = {}
    integrity = {}
    for arm in ARMS:
        rows = [row for row in scored if row["arm"] == arm]
        means[arm] = {metric: mean([row[metric] for row in rows]) for metric in METRICS}
        means[arm]["seed_style_abs"] = mean(variability[arm]["full_style"])
        means[arm]["seed_perspective_abs"] = mean(variability[arm]["perspective"])
        integrity[arm] = {
            "ending_class": dict(Counter(row["ending_class"] for row in rows)),
            "stop_reason": dict(Counter(row["stop_reason"] for row in rows)),
            "high_confidence_incomplete": sum(row["high_confidence_incomplete"] for row in rows),
            "n": len(rows),
        }
    decision = {}
    for arm in ("original_dpo", "blog_pass1", "multitask_pass2"):
        style = report[f"{arm}_minus_checkpoint_250"]["full_style"]
        perspective = report[f"{arm}_minus_checkpoint_250"]["perspective"]
        style_ok = style["mean_diff"] <= -0.025 and style["ci_high"] < 0
        perspective_ok = perspective["mean_diff"] <= 0.05 and not (perspective["ci_low"] > 0)
        decision[arm] = {
            "style_rule": style_ok, "perspective_rule": perspective_ok,
            "replaces_checkpoint_250": style_ok and perspective_ok,
        }
    payload = {"panel": "independent_64", "means": means, "integrity": integrity, "paired": report, "decision": decision}
    (EXP / "metrics/paired.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"means_style": {arm: means[arm]["full_style"] for arm in ARMS}, "decision": decision}, indent=2))


if __name__ == "__main__":
    main()
