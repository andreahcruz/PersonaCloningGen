"""Measure the existing 5e-6 128-pair run. No training."""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "experiments/EXP-20261127-005-dpo-scale-128"
LOCK = ROOT / "research_campaign/FINAL_CANDIDATE_LOCK.json"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    steps = [json.loads(line) for line in (PRIOR / "metrics/steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    panel = [json.loads(line) for line in (PRIOR / "metrics/panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    order = json.loads((PRIOR / "metrics/pair_order.json").read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    locked = next(row["sha256"] for row in lock["candidates"] if row["name"] == "checkpoint_250")
    visited6 = set(order["pass_1"][:6])
    visited32 = set(order["pass_1"][:32])

    def split(step: int, seen: set[str]) -> dict:
        rows = [row for row in panel if row["step"] == step]
        groups = {"visited": [], "unvisited": []}
        for row in rows:
            groups["visited" if row["id"] in seen else "unvisited"].append(row)
        out = {}
        for name, items in groups.items():
            if not items:
                continue
            chosen = sum(item["chosen_delta"] for item in items) / len(items)
            rejected = sum(item["rejected_delta"] for item in items) / len(items)
            out[name] = {"n": len(items), "chosen_delta": round(chosen, 2), "rejected_delta": round(rejected, 2)}
        return out

    def window(start: int, end: int) -> dict:
        rows = steps[start - 1:end]
        return {
            "mean_loss": round(sum(row["loss"] for row in rows) / len(rows), 6),
            "mean_grad_norm": round(sum(row["grad_norm"] for row in rows) / len(rows), 4),
            "l1_start": round(rows[0]["adapter_l1_from_init"], 2),
            "l1_end": round(rows[-1]["adapter_l1_from_init"], 2),
            "l1_change": round(rows[-1]["adapter_l1_from_init"] - rows[0]["adapter_l1_from_init"], 2),
        }

    state = torch.load(PRIOR / "raw/scale128/step_032/optimizer.pt", map_location="cpu", weights_only=False)
    exp_sq = 0.0
    exp_n = 0
    for slot in state["optimizer"]["state"].values():
        if "exp_avg" in slot:
            exp_sq += float(slot["exp_avg"].float().pow(2).sum())
            exp_n += slot["exp_avg"].numel()
    record = {
        "loss_is_pre_update": True,
        "loss_timing": "The stored loss uses the no-gradient policy log probabilities taken before backward and before optimizer.step.",
        "first_loss_below_0.001": next(row["step"] for row in steps if row["loss"] < 0.001),
        "step6_pre_update_loss": steps[5]["loss"],
        "step6_margin": steps[5]["preference_margin"],
        "step6_grad_norm": steps[5]["grad_norm"],
        "step6_l1": steps[5]["adapter_l1_from_init"],
        "steps_1_to_6": window(1, 6),
        "steps_7_to_32": window(7, 32),
        "steps_33_to_256": window(33, 256),
        "final_l1": steps[-1]["adapter_l1_from_init"],
        "mean_grad_norm_all": round(sum(row["grad_norm"] for row in steps) / len(steps), 4),
        "panel_step32_by_visit": split(32, visited32),
        "panel_step128_pass1_complete": split(128, set(order["pass_1"])),
        "adam_exp_avg_l2_at_step32": round(exp_sq ** 0.5, 4),
        "adam_exp_avg_rms_at_step32": round((exp_sq / exp_n) ** 0.5, 8),
        "checkpoint250_matches_lock": sha256_file(CHECKPOINT) == locked,
        "checkpoint250_sha256": sha256_file(CHECKPOINT),
    }
    out = Path(__file__).resolve().parents[1] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prior_intensity_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
