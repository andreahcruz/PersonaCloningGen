"""Paired confirmation contrasts. Does not generate."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval_tools.bootstrap_ci import summarize_paired  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "metrics" / "confirm_scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by = {(row["arm"], row["condition"], row["prompt_id"]): row for row in rows}
metrics = ["full_style", "fixed_200_style", "perspective", "unsupported_money", "unsupported_name_spans", "copied_evidence_12grams", "words"]
out = []
for arm in ("checkpoint_250", "seed_43", "blog_215"):
    for condition in ("dense", "style"):
        for metric in metrics:
            diffs = []
            for (_arm, _condition, prompt_id), row in by.items():
                if _arm == arm and _condition == "off" and (arm, condition, prompt_id) in by:
                    left = by[(arm, condition, prompt_id)][metric]
                    right = row[metric]
                    if left is None or right is None:
                        continue
                    diffs.append(left - right)
            summary = summarize_paired(diffs, seed=298)
            out.append({"contrast": f"{condition}_minus_off", "arm": arm, "metric": metric, **summary})
for arm in ("seed_43", "blog_215"):
    for condition in ("off", "dense", "style"):
        diffs = []
        for (_arm, _condition, prompt_id), row in by.items():
            if _arm == "checkpoint_250" and _condition == condition and (arm, condition, prompt_id) in by:
                left = by[(arm, condition, prompt_id)]["full_style"]
                right = row["full_style"]
                if left is None or right is None:
                    continue
                diffs.append(left - right)
        summary = summarize_paired(diffs, seed=298)
        out.append({"contrast": "arm_minus_250", "arm": arm, "condition": condition, "metric": "full_style", **summary})
(EXP / "metrics" / "confirm_contrasts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for row in out:
    if row["metric"] in {"full_style", "perspective", "copied_evidence_12grams"}:
        print(row["contrast"], row["arm"], row.get("condition", ""), row["metric"], round(row["mean_diff"], 3), round(row["ci_low"], 3), round(row["ci_high"], 3), round(row["p_value"], 3))
