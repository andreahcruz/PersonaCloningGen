import json
from pathlib import Path

data = json.loads(Path(__file__).resolve().parents[1].joinpath("metrics/training.json").read_text(encoding="utf-8"))
for entry in data["logs"]:
    if entry.get("loss") is None:
        continue
    print(entry["step"], entry["available_ram_bytes"], entry["sequence_length"], entry["gpu_reserved"], entry["reclaimable_bytes"])
