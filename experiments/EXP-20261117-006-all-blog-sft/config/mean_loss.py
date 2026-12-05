"""Mean of logged optimizer-step losses across RAM restarts. Not the resume-slice average."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
losses = {}
for path in sorted((EXP / "metrics").glob("training*.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    for entry in report.get("logs") or []:
        if entry.get("loss") is not None and entry.get("step") is not None:
            losses[int(entry["step"])] = float(entry["loss"])
values = [losses[step] for step in sorted(losses)]
print(json.dumps({"steps_with_loss": len(values), "min_step": min(losses), "max_step": max(losses), "mean_loss": sum(values) / len(values), "last_10_mean": sum(values[-10:]) / 10}))
