"""Apply the predeclared validation rule. Does not read the test sample."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ORDER = ["step-50", "step-100", "step-150", "step-200", "step-215"]


def metric(report: dict, arm: str, name: str) -> dict:
    return report["paired_minus_checkpoint_250"][arm]["pooled"][name]


def rate(report: dict, arm: str, field: str) -> float:
    values = []
    for stratum in ("dear_saastr", "conventional"):
        row = report["arms"][stratum].get(arm)
        base = report["arms"][stratum]["checkpoint_250"]
        if row and row["n"] and base["n"]:
            values.append(row[field] / row["n"] - base[field] / base["n"])
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    report = json.loads((EXP / "metrics/validation_scores.json").read_text(encoding="utf-8"))
    decisions = []
    eligible = []
    for arm in ORDER:
        if arm not in report["paired_minus_checkpoint_250"]:
            continue
        style = metric(report, arm, "style")
        perspective = metric(report, arm, "perspective")
        copy_rise = rate(report, arm, "source_copy_drafts")
        cite_rise = rate(report, arm, "citation_drafts")
        sentence_drop = -rate(report, arm, "sentence_final")
        improved = []
        if style["mean_diff"] is not None and style["mean_diff"] <= -0.05:
            improved.append(style)
        if perspective["mean_diff"] is not None and perspective["mean_diff"] <= -0.05:
            improved.append(perspective)
        guardrail_fail = copy_rise > 0.10 or cite_rise > 0.10 or sentence_drop > 0.15
        other_regression = (
            (style["mean_diff"] or 0) > 0.05 or (perspective["mean_diff"] or 0) > 0.05
        )
        interval_fail = any(item["ci_high"] is None or item["ci_high"] >= 0.02 for item in improved)
        ok = bool(improved) and not guardrail_fail and not other_regression and not interval_fail
        combined = None
        if style["mean_diff"] is not None and perspective["mean_diff"] is not None:
            combined = (style["mean_diff"] + perspective["mean_diff"]) / 2
        row = {
            "arm": arm,
            "style_mean_diff": style["mean_diff"],
            "style_ci": [style["ci_low"], style["ci_high"]],
            "perspective_mean_diff": perspective["mean_diff"],
            "perspective_ci": [perspective["ci_low"], perspective["ci_high"]],
            "combined": combined,
            "copy_rate_rise": copy_rise,
            "citation_rate_rise": cite_rise,
            "sentence_final_drop": sentence_drop,
            "eligible": ok,
        }
        decisions.append(row)
        if ok:
            eligible.append(row)
    winner = None
    if eligible:
        best = min(row["combined"] for row in eligible)
        winner = next(row for row in eligible if row["combined"] <= best + 0.02)
    decision = {
        "winner": None if winner is None else winner["arm"],
        "retain_checkpoint_250": winner is None,
        "decisions": decisions,
        "reference_counts": report["reference_counts"],
    }
    (EXP / "metrics/selection.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
