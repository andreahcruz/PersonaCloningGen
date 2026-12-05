import hashlib
import json
import statistics
from pathlib import Path

root = Path("experiments/EXP-20261119-002-retrieval-conditioned-sft")
paths = {
    "arm_a_snapshot": root / "snapshots/arm_a/step-60/adapter_model.safetensors",
    "arm_b_snapshot": root / "snapshots/arm_b/step-60/adapter_model.safetensors",
    "checkpoint_250": Path(
        "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
    ),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


for name, path in paths.items():
    print(name, sha(path))

losses = {}
for arm in ("arm_a", "arm_b"):
    state = json.loads((root / "adapter" / arm / "checkpoint-60" / "trainer_state.json").read_text(encoding="utf-8"))
    values = [row["loss"] for row in state["log_history"] if "loss" in row]
    losses[arm] = values
    print(arm, "mean", round(statistics.fmean(values), 4), "median", round(statistics.median(values), 4))
diffs = [right - left for left, right in zip(losses["arm_a"], losses["arm_b"])]
print("b_minus_a_mean", round(statistics.fmean(diffs), 4), "max_abs", round(max(abs(item) for item in diffs), 4))
