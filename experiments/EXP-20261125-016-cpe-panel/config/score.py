"""Score the 24-title Critique-Post-Edit panel. October metrics stay unchanged."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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

spec = importlib.util.spec_from_file_location(
    "score_suite", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
ARMS = ("checkpoint250", "hybrid", "ppo", "refresh")


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return round(sum(values) / len(values), 3) if values else None


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 96:
        raise SystemExit(f"expected 96 drafts, found {len(rows)}")
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    scored = []
    for row in rows:
        fixed, status = fixed_length_distance(row["output"], 200, lambda text: style_distance(text, style))
        numbers = set(re.findall(r"\d+(?:\.\d+)?%?", row["output"])) - set(re.findall(r"\d+(?:\.\d+)?%?", row["title"]))
        scored.append({
            **row,
            "style": style_distance(row["output"], style),
            "fixed_200_style": fixed,
            "fixed_status": status,
            "perspective": style_distance(row["output"], perspective),
            "topic": suite.topic_coverage(row["title"], row["output"]),
            "completion": 1.0 if sentence_final(row["output"]) else 0.0,
            "repetition": suite.repetition(row["output"]),
            "numbers_not_in_title": len(numbers),
        })
    by_key = {(row["arm"], row["id"]): row for row in scored}
    summary = {}
    for arm in ARMS:
        subset = [row for row in scored if row["arm"] == arm]
        summary[arm] = {
            "style": mean([row["style"] for row in subset]),
            "fixed_200_style": mean([row["fixed_200_style"] for row in subset]),
            "fixed_200_scored": sum(row["fixed_status"] == "scored" for row in subset),
            "perspective": mean([row["perspective"] for row in subset]),
            "topic": mean([row["topic"] for row in subset]),
            "completion": mean([row["completion"] for row in subset]),
            "repetition": mean([row["repetition"] for row in subset]),
            "words": mean([row["words"] for row in subset]),
            "numbers_not_in_title": mean([row["numbers_not_in_title"] for row in subset]),
            "n": len(subset),
        }
    paired = {}
    for arm in ARMS[1:]:
        diffs = {name: [] for name in ("style", "fixed_200_style", "perspective", "topic", "words")}
        for row in scored:
            if row["arm"] != "checkpoint250":
                continue
            other = by_key[(arm, row["id"])]
            diffs["style"].append(other["style"] - row["style"])
            diffs["perspective"].append(other["perspective"] - row["perspective"])
            diffs["topic"].append((other["topic"] or 0) - (row["topic"] or 0))
            diffs["words"].append(other["words"] - row["words"])
            if row["fixed_200_style"] is not None and other["fixed_200_style"] is not None:
                diffs["fixed_200_style"].append(other["fixed_200_style"] - row["fixed_200_style"])
        paired[arm] = {name: summarize_paired(values, seed=298) for name, values in diffs.items()}
    report = {"means": summary, "paired_minus_checkpoint250": paired, "seed": 298}
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for arm, metrics in paired.items():
        style = metrics["style"]
        perspective = metrics["perspective"]
        print(arm, "style", style["mean_diff"], style["ci_low"], style["ci_high"], "perspective", perspective["mean_diff"], perspective["ci_low"], perspective["ci_high"])


if __name__ == "__main__":
    main()
