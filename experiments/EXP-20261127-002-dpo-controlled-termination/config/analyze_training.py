"""Summarize category A and B training dynamics from the frozen logs."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def share(chosen, rejected):
    return abs(rejected) / (abs(chosen) + abs(rejected)) if abs(chosen) + abs(rejected) else None


def main() -> None:
    steps = read_jsonl(EXP / "metrics" / "steps.jsonl")
    panel = read_jsonl(EXP / "metrics" / "panel.jsonl")
    summary = {"by_step": {}}
    for step in (0, 6, 12, 18, 24):
        block = {}
        for category in ("premature_termination", "appropriate_termination"):
            rows = [row for row in panel if row["step"] == step and row["category"] == category]
            chosen = mean(rows, "chosen_delta") if step else 0.0
            rejected = mean(rows, "rejected_delta") if step else 0.0
            if step == 0:
                chosen = mean(rows, "chosen_delta")
                rejected = mean(rows, "rejected_delta")
            block[category] = {
                "n": len(rows),
                "chosen_logprob": mean(rows, "chosen_logprob"),
                "rejected_logprob": mean(rows, "rejected_logprob"),
                "chosen_delta": mean(rows, "chosen_delta"),
                "rejected_delta": mean(rows, "rejected_delta"),
                "chosen_per_token": mean(rows, "chosen_per_token"),
                "rejected_per_token": mean(rows, "rejected_per_token"),
                "raw_margin": mean(rows, "chosen_delta") - mean(rows, "rejected_delta"),
                "rejected_side_share": share(mean(rows, "chosen_delta"), mean(rows, "rejected_delta")),
                "chosen_eot": mean(rows, "chosen_eot"),
                "rejected_eot": mean(rows, "rejected_eot"),
                "preference_accuracy": sum((row["chosen_delta"] - row["rejected_delta"]) > 0 for row in rows) / len(rows),
            }
        summary["by_step"][str(step)] = block
    for category in ("premature_termination", "appropriate_termination"):
        rows = [row for row in steps if row["category"] == category]
        summary[category + "_training"] = {
            "mean_loss": mean(rows, "loss"),
            "mean_raw_margin": mean(rows, "raw_margin"),
            "mean_grad_norm": mean(rows, "grad_norm"),
            "mean_chosen_delta": mean(rows, "chosen_delta"),
            "mean_rejected_delta": mean(rows, "rejected_delta"),
            "positive_margin_steps": sum(row["raw_margin"] > 0 for row in rows),
            "steps": len(rows),
        }
    summary["peak_allocated_mib"] = max(row["peak_allocated_mib"] for row in steps)
    summary["max_nvidia_mib"] = max(row["nvidia_used_mib"] for row in steps)
    summary["max_shared_mib"] = max(row["shared_mib"] for row in steps)
    summary["all_finite"] = all(row["grad_finite"] for row in steps)
    (EXP / "metrics" / "category_dynamics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
