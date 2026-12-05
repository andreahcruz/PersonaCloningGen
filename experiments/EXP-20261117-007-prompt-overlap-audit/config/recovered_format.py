"""Count tweet embeds in the recoverable blogs and in the blogs already trained."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
TRAIN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/BLOG_COVERAGE_MANIFEST.jsonl"

by_line = {}
for index, line in enumerate(CLEAN.read_text(encoding="utf-8").splitlines(), start=1):
    if line.strip():
        by_line[index] = json.loads(line)
line_of = {}
for line in LEDGER.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        if row.get("source") == "blog":
            line_of[row["id"]] = row["source_line"]
recoverable = [json.loads(line)["id"] for line in (EXP / "RECOVERABLE_BLOGS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
trained = [json.loads(line)["id"] for line in TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]

def has_embed(source_id: str) -> bool:
    body = by_line[line_of[source_id]].get("content") or ""
    return "pic.twitter.com" in body or "t.co/" in body

print("recoverable", len(recoverable), "embeds", sum(has_embed(item) for item in recoverable))
print("trained", len(trained), "embeds", sum(has_embed(item) for item in trained))
print("recoverable dear", sum(json.loads(line)["title"].lower().startswith("dear saastr") for line in (EXP / "RECOVERABLE_BLOGS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()))
print("trained dear", sum((json.loads(line).get("title") or "").lower().startswith("dear saastr") for line in TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()))
