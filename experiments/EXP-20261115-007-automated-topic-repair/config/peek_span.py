import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deterministic import longest_shared_span

ROOT = Path(__file__).resolve().parents[3]
admitted = {}
for line in (ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl").open(encoding="utf-8"):
    if line.strip():
        row = json.loads(line)
        admitted[row["id"]] = row["body"]
topic = "requiring VCs to be nominated by woman founders at SaaStrAnnual"
print("span", longest_shared_span(topic, admitted["x:17486"]))
print(admitted["x:17486"][:500])
