"""Exact-text check of style-accepted short posts against the length-eligible ledger."""
import json
from pathlib import Path

root = Path("experiments/EXP-20261115-003-expanded-coverage-proposal")
ledger = {}
path = Path("experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl")
# The ledger has no body. Use ownership plus cleaned exact hashes already stored as body_sha256.
owned = {}
for line in path.open(encoding="utf-8"):
    if line.strip():
        row = json.loads(line)
        owned.setdefault(row["body_sha256"], set()).add((row["split"], row["id"]))
shorts = []
for line in (root / "raw/short_social_flags.jsonl").open(encoding="utf-8"):
    if line.strip():
        row = json.loads(line)
        if row.get("style_accept"):
            shorts.append(row)
print("style", len(shorts), "owned hashes", len(owned))
print("proposed train", sum(1 for row in shorts if row.get("train_proposal")))
print("proposed not train", sum(1 for row in shorts if row.get("proposed_split") and row.get("proposed_split") != "train"))
