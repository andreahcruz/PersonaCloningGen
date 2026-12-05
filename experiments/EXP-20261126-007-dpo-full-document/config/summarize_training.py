"""CPU summary of the two training arms versus the eager replay."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
METRICS = EXP / "metrics"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    replay = {row["step"]: row for row in read_jsonl(ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/metrics/seed_299_steps.jsonl")}
    short = {row["step"]: row for row in read_jsonl(METRICS / "short_896_steps.jsonl")}
    full = {row["step"]: row for row in read_jsonl(METRICS / "full_5137_steps.jsonl")}
    exposure = json.loads((METRICS / "token_exposure.json").read_text(encoding="utf-8"))
    gaps = json.loads((METRICS / "reference_gap_versus_eager_cache.json").read_text(encoding="utf-8"))
    refs = json.loads((METRICS / "references.json").read_text(encoding="utf-8"))
    compare = []
    for step in range(1, 25):
        left, right = short[step], replay[step]
        compare.append({
            "step": step,
            "pair_id": left["pair_id"],
            "loss_short": left["loss"],
            "loss_replay": right["loss"],
            "margin_short": left["preference_margin"],
            "margin_replay": right["preference_margin"],
            "chosen_side_short": left["implicit_reward_chosen"],
            "rejected_side_short": left["implicit_reward_rejected"],
            "chosen_side_replay": right["implicit_reward_chosen"],
            "rejected_side_replay": right["implicit_reward_rejected"],
            "grad_short": left["grad_norm"],
            "grad_replay": right["grad_norm"],
            "l1_short": left["adapter_l1_from_init"],
            "l1_replay": right["adapter_l1_from_init"],
            "acc_short": left["preference_accuracy"],
            "acc_replay": right["preference_accuracy"],
            "chosen_logprob_gap": left["policy_chosen_logprob"] - right["policy_chosen_logprob"],
            "rejected_logprob_gap": left["policy_rejected_logprob"] - right["policy_rejected_logprob"],
        })
    full_rows = []
    for step in range(1, 25):
        row = full[step]
        full_rows.append({
            "step": step,
            "pair_id": row["pair_id"],
            "loss": row["loss"],
            "margin": row["preference_margin"],
            "chosen_side": row["implicit_reward_chosen"],
            "rejected_side": row["implicit_reward_rejected"],
            "grad_norm": row["grad_norm"],
            "l1": row["adapter_l1_from_init"],
            "accuracy": row["preference_accuracy"],
            "chosen_tokens": row["chosen_completion_tokens"],
            "rejected_tokens": row["rejected_completion_tokens"],
            "seconds": row["step_seconds"],
            "peak_allocated_mib": row["peak_allocated_mib"],
            "reserved_mib": row["reserved_mib"],
            "nvidia_used_mib": row["nvidia_used_mib"],
            "shared_mib": row["shared_mib"],
            "ram_mib": row["system_ram_used_mib"],
            "grad_finite": row["grad_finite"],
        })
    short_resource = {
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in short.values()),
        "reserved_mib": max(row["reserved_mib"] for row in short.values()),
        "nvidia_used_mib": max(row["nvidia_used_mib"] for row in short.values()),
        "shared_mib": max(row["shared_mib"] for row in short.values()),
        "ram_mib": max(row["system_ram_used_mib"] for row in short.values()),
        "seconds": sum(row["step_seconds"] for row in short.values()),
        "all_finite": all(row["grad_finite"] for row in short.values()),
    }
    full_resource = {
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in full.values()),
        "reserved_mib": max(row["reserved_mib"] for row in full.values()),
        "nvidia_used_mib": max(row["nvidia_used_mib"] for row in full.values()),
        "shared_mib": max(row["shared_mib"] for row in full.values()),
        "ram_mib": max(row["system_ram_used_mib"] for row in full.values()),
        "seconds": sum(row["step_seconds"] for row in full.values()),
        "all_finite": all(row["grad_finite"] for row in full.values()),
    }

    def exposure_totals(arm: str) -> dict:
        rows = exposure[arm]
        return {
            "chosen_completion": sum(row["chosen_completion_tokens"] for row in rows),
            "rejected_completion": sum(row["rejected_completion_tokens"] for row in rows),
            "chosen_eot": sum(1 for row in rows if row["chosen_eot"]),
            "rejected_eot": sum(1 for row in rows if row["rejected_eot"]),
            "chosen_truncated": sum(1 for row in rows if row["chosen_truncated"]),
            "max_ratio": max(row["length_ratio"] for row in rows),
            "mean_ratio": sum(row["length_ratio"] for row in rows) / len(rows),
        }

    def panel_summary(path: Path, arm: str) -> dict:
        grouped = {}
        for row in read_jsonl(path):
            grouped.setdefault(row["step"], []).append(row)
        summary = {}
        for step, rows in grouped.items():
            margins = []
            chosen_sides = []
            rejected_sides = []
            for row in rows:
                ref = refs[arm][row["id"]]
                chosen_side = row["chosen_logprob"] - ref["chosen_logprob"]
                rejected_side = row["rejected_logprob"] - ref["rejected_logprob"]
                margins.append(chosen_side - rejected_side)
                chosen_sides.append(chosen_side)
                rejected_sides.append(rejected_side)
            summary[str(step)] = {
                "mean_margin": sum(margins) / len(margins),
                "accuracy": sum(value > 0 for value in margins) / len(margins),
                "mean_chosen_side": sum(chosen_sides) / len(chosen_sides),
                "mean_rejected_side": sum(rejected_sides) / len(rejected_sides),
                "mean_chosen_per_token": sum(row["chosen_per_token"] for row in rows) / len(rows),
                "mean_rejected_per_token": sum(row["rejected_per_token"] for row in rows) / len(rows),
            }
        return summary

    replay_panel = {}
    for row in read_jsonl(ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/metrics/seed_299_panel.jsonl"):
        replay_panel.setdefault(row["step"], {})[row["id"]] = row
    short_panel = {}
    for row in read_jsonl(METRICS / "short_896_panel.jsonl"):
        short_panel.setdefault(row["step"], {})[row["id"]] = row
    panel_gaps = []
    for step, rows in short_panel.items():
        for pair_id, row in rows.items():
            other = replay_panel[step][pair_id]
            panel_gaps.append({
                "step": step,
                "id": pair_id,
                "chosen_gap": row["chosen_logprob"] - other["chosen_logprob"],
                "rejected_gap": row["rejected_logprob"] - other["rejected_logprob"],
            })

    gap_values = [value for pair in gaps.values() for value in pair.values()]
    payload = {
        "short_versus_replay": compare,
        "full_steps": full_rows,
        "short_resource": short_resource,
        "full_resource": full_resource,
        "exposure": {arm: exposure_totals(arm) for arm in ("short_896", "full_5137")},
        "reference_gap_max": max(gap_values),
        "reference_gap_mean": sum(gap_values) / len(gap_values),
        "reference_seconds": refs.get("__seconds__"),
        "short_panel": panel_summary(METRICS / "short_896_panel.jsonl", "short_896"),
        "full_panel": panel_summary(METRICS / "full_5137_panel.jsonl", "full_5137"),
        "panel_logprob_gap_abs_max": max(max(abs(row["chosen_gap"]), abs(row["rejected_gap"])) for row in panel_gaps),
        "panel_logprob_gap_abs_mean": sum(abs(row["chosen_gap"]) + abs(row["rejected_gap"]) for row in panel_gaps) / (2 * len(panel_gaps)),
    }
    (METRICS / "trajectory_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "short_resource": short_resource,
        "full_resource": full_resource,
        "exposure": payload["exposure"],
        "short_panel": payload["short_panel"],
        "full_panel": payload["full_panel"],
        "panel_gap_max": payload["panel_logprob_gap_abs_max"],
        "panel_gap_mean": payload["panel_logprob_gap_abs_mean"],
        "ref_gap_max": payload["reference_gap_max"],
    }, indent=2))


if __name__ == "__main__":
    main()
