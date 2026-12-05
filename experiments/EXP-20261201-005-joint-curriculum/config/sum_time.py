import json
from pathlib import Path

root = Path("experiments/EXP-20261201-005-joint-curriculum/metrics")
for name in ("train_persona_0.0001.jsonl", "train_joint_0.0001.jsonl", "probe_1e-4.jsonl", "probe_2e-5.jsonl"):
    rows = [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(name, "steps", len(rows), "seconds", round(sum(row["seconds"] for row in rows), 1),
          "max_nvidia", max(row["nvidia_peak_mib"] for row in rows),
          "max_reserved", max(row["torch_peak_reserved_mib"] for row in rows),
          "max_shared", max(row["shared_peak_mib"] for row in rows),
          "last_loss", rows[-1]["loss"])
