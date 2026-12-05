import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def history(path: Path) -> list[dict]:
    state = json.loads(path.read_text(encoding="utf-8"))
    return [row for row in state.get("log_history", []) if "loss" in row]


final = EXP / "adapter" / "final" / "adapter_model.safetensors"
original = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
report = json.loads((EXP / "metrics" / "training.json").read_text(encoding="utf-8"))
logs = history(EXP / "adapter" / "checkpoint-250" / "trainer_state.json")
original_logs = history(
    ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/trainer_state.json"
)
summary = {
    "seed43_adapter_sha256": sha256_file(final),
    "checkpoint250_sha256": sha256_file(original),
    "checkpoint250_unchanged": report.get("checkpoint_250_unchanged"),
    "optimizer_steps": report.get("optimizer_steps"),
    "supervised_tokens": report.get("supervised_tokens"),
    "supervised_tokens_seen_this_slice": report.get("supervised_tokens_seen"),
    "seconds_this_slice": report.get("seconds"),
    "logged_steps": len(logs),
    "first_loss": logs[0] if logs else None,
    "last_loss": logs[-1] if logs else None,
    "mean_logged_loss": sum(row["loss"] for row in logs) / len(logs) if logs else None,
    "original_logged_steps": len(original_logs),
    "original_first": original_logs[0] if original_logs else None,
    "original_last": original_logs[-1] if original_logs else None,
}
(EXP / "metrics" / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
