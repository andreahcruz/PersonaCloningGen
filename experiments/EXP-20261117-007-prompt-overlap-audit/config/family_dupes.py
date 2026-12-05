"""Compare recoverable blogs that share a family."""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"


def trigrams(text: str) -> set[str]:
    words = re.findall(r"\w+", text.casefold())
    return {" ".join(words[index:index + 3]) for index in range(len(words) - 2)}


rows = [json.loads(line) for line in (EXP / "raw/overlap_classified.jsonl").read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line)["recoverable"]]
by_line = {}
for index, line in enumerate(CLEAN.read_text(encoding="utf-8").splitlines(), start=1):
    if line.strip():
        by_line[index] = json.loads(line)
ledger_line = {}
for line in LEDGER.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("source") == "blog":
        ledger_line[row["id"]] = row["source_line"]
families = defaultdict(list)
for row in rows:
    families[row["group_id"]].append(row)
for group, members in families.items():
    if len(members) < 2:
        continue
    print("FAMILY", group[:12], len(members))
    bodies = {}
    for row in members:
        source = by_line[ledger_line[row["id"]]]
        bodies[row["id"]] = source.get("content") or ""
        print(" ", row["id"], row["body_words"], (row["title"] or "")[:100])
    ids = list(bodies)
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            a, b = trigrams(bodies[ids[left]]), trigrams(bodies[ids[right]])
            score = len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0
            if score >= 0.5:
                print(f"  pair {ids[left]} {ids[right]} cosine {score:.3f}")
