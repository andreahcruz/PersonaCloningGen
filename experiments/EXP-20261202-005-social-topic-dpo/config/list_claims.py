"""List topic posts that contain a distinctive claim phrase."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
CURRICULUM = ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl"
PHRASES = [
    "mis-hire", "mis hire", "mishire", "recruiter", "personal quota", "carry a quota",
    "net revenue retention", "nrr", "lagging", "first sdr", "sdrs", "customer success",
    "second product", "competitor", "board update", "founder-led", "on the first call",
    "seed round", "how much to raise", "higher price", "price increase", "chatgpt",
]
counts = {phrase: {"x": 0, "linkedin": 0} for phrase in PHRASES}
with CURRICULUM.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("kind") != "topic" or row.get("medium") not in ("x", "linkedin"):
            continue
        text = (row.get("output") or "").casefold()
        for phrase in PHRASES:
            if phrase in text:
                counts[phrase][row["medium"]] += 1
for phrase, item in counts.items():
    print(f"{item['x']:4} x {item['linkedin']:3} li  {phrase}")
