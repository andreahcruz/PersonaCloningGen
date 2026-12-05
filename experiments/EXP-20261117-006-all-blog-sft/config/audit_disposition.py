import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}


def roundup(row):
    title = (row.get("title") or "").lower()
    return row.get("id") in KNOWN or ("session" in title and ("top 10" in title or "most popular" in title))


rows = []
with LEDGER.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("source") != "blog" or row.get("reasons") or roundup(row):
            continue
        rows.append(row)
print("keys", sorted(rows[0].keys()))
print("disposition", Counter(row.get("disposition") for row in rows))
print("authorship", Counter(row.get("authorship") for row in rows))
print("tokens max", max(row.get("tokens") or 0 for row in rows), "missing", sum(row.get("tokens") is None for row in rows))
