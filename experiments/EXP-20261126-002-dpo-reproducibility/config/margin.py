"""Summarize the two training logs. Does not print preference text."""
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter/adapter_model.safetensors"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (EXP / "metrics" / name).read_text(encoding="utf-8").splitlines()]


a = rows("seed_299_steps.jsonl")
b = rows("seed_301_steps.jsonl")
keys = [key for key in a[0] if key != "seed"]
step_mismatch_counts = {}
for left, right in zip(a, b):
    for key in keys:
        if left[key] != right[key]:
            step_mismatch_counts[key] = step_mismatch_counts.get(key, 0) + 1
panel_a = rows("seed_299_panel.jsonl")
panel_b = rows("seed_301_panel.jsonl")
panel_mismatches = 0
for left, right in zip(panel_a, panel_b):
    for key in ("step", "id", "chosen_logprob", "rejected_logprob"):
        if left[key] != right[key]:
            panel_mismatches += 1

base = {(row["id"]): row for row in panel_a if row["step"] == 0}
checkpoints = []
for step in (0, 6, 12, 18, 24):
    items = [row for row in panel_a if row["step"] == step]
    chosen_deltas = []
    rejected_deltas = []
    chosen_token_deltas = []
    rejected_token_deltas = []
    margins = []
    for row in items:
        start = base[row["id"]]
        chosen_delta = row["chosen_logprob"] - start["chosen_logprob"]
        rejected_delta = row["rejected_logprob"] - start["rejected_logprob"]
        chosen_deltas.append(chosen_delta)
        rejected_deltas.append(rejected_delta)
        margins.append(0.1 * (chosen_delta - rejected_delta))
        chosen_token_deltas.append(chosen_delta / row["chosen_completion_tokens"])
        rejected_token_deltas.append(rejected_delta / row["rejected_completion_tokens"])
    checkpoints.append({
        "step": step,
        "mean_chosen_logprob_delta": sum(chosen_deltas) / len(chosen_deltas),
        "mean_rejected_logprob_delta": sum(rejected_deltas) / len(rejected_deltas),
        "mean_chosen_per_token_delta": sum(chosen_token_deltas) / len(chosen_token_deltas),
        "mean_rejected_per_token_delta": sum(rejected_token_deltas) / len(rejected_token_deltas),
        "mean_preference_margin": sum(margins) / len(margins),
        "pairs_chosen_up": sum(delta > 0 for delta in chosen_deltas),
        "pairs_rejected_down": sum(delta < 0 for delta in rejected_deltas),
        "pairs_margin_positive": sum(margin > 0 for margin in margins),
    })

visits = []
for index in range(12):
    first, second = a[index], a[index + 12]
    visits.append({
        "pair_id": first["pair_id"],
        "first_step": first["step"],
        "second_step": second["step"],
        "chosen_logprob_change": second["policy_chosen_logprob"] - first["policy_chosen_logprob"],
        "rejected_logprob_change": second["policy_rejected_logprob"] - first["policy_rejected_logprob"],
        "margin_first": first["preference_margin"],
        "margin_second": second["preference_margin"],
    })

replay_path = EXP / "raw/seed_299/step_24/adapter/adapter_model.safetensors"
original_weights = load_file(ORIGINAL)
replay_weights = load_file(replay_path)
worst = 0.0
for key in original_weights:
    delta = (original_weights[key].float() - replay_weights[key].float()).abs().max().item()
    worst = max(worst, delta)

summary = {
    "checkpoint250_safetensors_sha256": sha(CHECKPOINT),
    "original_dpo_safetensors_sha256": sha(ORIGINAL),
    "replay_step24_safetensors_sha256": sha(replay_path),
    "replay_step24_matches_original_safetensors": sha(ORIGINAL) == sha(replay_path),
    "max_abs_weight_diff_vs_original": worst,
    "step_log_mismatch_counts_between_seeds": step_mismatch_counts,
    "panel_field_mismatches_between_seeds": panel_mismatches,
    "step1_matches_archived_grad_and_logprobs": (
        a[0]["grad_norm"] == 108.65106201171875
        and a[0]["policy_chosen_logprob"] == -909.9801635742188
        and a[0]["policy_rejected_logprob"] == -700.9080810546875
    ),
    "step24_loss": a[-1]["loss"],
    "archived_final_loss": 1.4186664065718446e-09,
    "learning_rate_constant": sorted({row["learning_rate"] for row in a}) == [5e-06],
    "panel": checkpoints,
    "pair_visits": visits,
    "mean_chosen_change_between_visits": sum(item["chosen_logprob_change"] for item in visits) / 12,
    "mean_rejected_change_between_visits": sum(item["rejected_logprob_change"] for item in visits) / 12,
}
(EXP / "metrics" / "margin_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("step24_matches_original", summary["replay_step24_matches_original_safetensors"])
print("step_mismatch_keys", step_mismatch_counts, "panel_mismatches", panel_mismatches)
print("step24_loss", summary["step24_loss"])
for row in checkpoints:
    print(row["step"], round(row["mean_chosen_logprob_delta"], 3), round(row["mean_rejected_logprob_delta"], 3), round(row["mean_preference_margin"], 3))
