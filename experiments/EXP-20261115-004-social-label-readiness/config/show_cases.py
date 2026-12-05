"""Print development bodies used to design the content classes. Not a validation sample."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
WANTED = {
    "linkedin:1369", "linkedin:1587", "linkedin:44", "linkedin:829",
    "x:1731", "x:241", "x:11499", "x:23769", "linkedin:1761",
}
with ADMITTED.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row["id"] in WANTED:
            print("=" * 20, row["id"], "words", len(row["body"].split()))
            print(row["body"][:1800])
            print()
