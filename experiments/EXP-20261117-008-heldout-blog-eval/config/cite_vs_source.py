"""Count generated citation strings that do not appear in the prompted article."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
line_of = {}
for line in LEDGER.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        if row.get("source") == "blog":
            line_of[row["id"]] = row["source_line"]
cleaned = {}
for index, line in enumerate(CLEAN.read_text(encoding="utf-8").splitlines(), start=1):
    if line.strip():
        cleaned[index] = json.loads(line)
drafts = [json.loads(line) for line in (EXP / "PAIRED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
pattern = re.compile(r"https?://t\.co/\w+|pic\.twitter\.com/\w+|@jasonlk", re.I)
totals = {}
for row in drafts:
    source = cleaned[line_of[row["source_id"]]].get("content") or ""
    found = pattern.findall(row["answer"])
    missing = [item for item in found if item.lower() not in source.lower()]
    key = (row["arm"], row["stratum"])
    bucket = totals.setdefault(key, {"drafts_with_artifact": 0, "artifacts": 0, "not_in_source": 0})
    if found:
        bucket["drafts_with_artifact"] += 1
    bucket["artifacts"] += len(found)
    bucket["not_in_source"] += len(missing)
for key, value in sorted(totals.items()):
    print(key, value)
