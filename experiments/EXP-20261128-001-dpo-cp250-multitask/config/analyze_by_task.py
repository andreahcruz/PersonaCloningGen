"""By-task preference dynamics from the frozen multitask run. Does not train."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dist(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]
    return {"n": len(ordered), "min": at(0), "p50": at(0.5), "p90": at(0.9), "max": ordered[-1], "mean": sum(ordered) / len(ordered)}


def main() -> None:
    steps = read_jsonl(EXP / "metrics/steps.jsonl")
    panel = read_jsonl(EXP / "metrics/panel.jsonl")
    if len(steps) != 8000:
        raise SystemExit(f"expected 8000 logged steps, found {len(steps)}")
    tasks = sorted({row["task_key"] for row in steps})
    report = {"steps": len(steps), "tasks": {}}
    for task in tasks:
        rows = [row for row in steps if row["task_key"] == task]
        first = [row for row in rows if row["first_visit"]]
        second = [row for row in rows if not row["first_visit"]]
        below = [row["step"] for row in first if row["pre_update_loss"] < 0.001]
        report["tasks"][task] = {
            "visits": len(rows),
            "first_visit_loss": dist([row["pre_update_loss"] for row in first]),
            "second_visit_loss": dist([row["pre_update_loss"] for row in second]),
            "first_loss_below_0_001_step": min(below) if below else None,
            "first_visits_loss_below_0_001": len(below),
            "first_visit_margin": dist([row["pre_update_margin"] for row in first]),
            "second_visit_margin": dist([row["pre_update_margin"] for row in second]),
            "first_chosen_delta": dist([row["chosen_delta"] for row in first]),
            "first_rejected_delta": dist([row["rejected_delta"] for row in first]),
            "second_chosen_delta": dist([row["chosen_delta"] for row in second]),
            "second_rejected_delta": dist([row["rejected_delta"] for row in second]),
            "first_chosen_per_token": dist([row["chosen_per_token"] for row in first]),
            "first_rejected_per_token": dist([row["rejected_per_token"] for row in first]),
            "second_chosen_per_token": dist([row["chosen_per_token"] for row in second]),
            "second_rejected_per_token": dist([row["rejected_per_token"] for row in second]),
            "first_grad_norm": dist([row["grad_norm"] for row in first]),
            "second_grad_norm": dist([row["grad_norm"] for row in second]),
            "first_update_norm": dist([row["update_norm"] for row in first]),
            "second_update_norm": dist([row["update_norm"] for row in second]),
            "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        }
    for step in (0, 4000, 8000):
        rows = [row for row in panel if row["step"] == step]
        report.setdefault("panel", {})[str(step)] = {}
        for task in tasks:
            items = [row for row in rows if row.get("task_key") == task]
            report["panel"][str(step)][task] = {
                "n": len(items),
                "chosen_delta": dist([row["chosen_delta"] for row in items]),
                "rejected_delta": dist([row["rejected_delta"] for row in items]),
                "chosen_per_token": dist([row["chosen_per_token"] for row in items]),
                "rejected_per_token": dist([row["rejected_per_token"] for row in items]),
            }
    destination = EXP / "metrics/by_task.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", destination, "tasks", len(tasks))


if __name__ == "__main__":
    main()
