import json
from pathlib import Path
root = Path(__file__).resolve().parents[3]
path = root / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
hold = {"blog:2126", "blog:2998"}
total = n = hold_tokens = 0
with path.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row["split"] == "train" and row["source"] == "blog":
            n += 1
            total += row["supervised_tokens"]
            if row["id"] in hold:
                hold_tokens += row["supervised_tokens"]
print("blogs", n, "tokens", total, "hold", hold_tokens, "ordinary", total - hold_tokens)
