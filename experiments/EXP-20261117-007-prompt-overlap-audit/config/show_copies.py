"""Show the copied phrases in context and any social-format lines."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/raw/blog_generations.jsonl"
TRAIN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
PHRASES = [
    "at least in the short term",
    "make sure you re ready for a vp",
    "note an updated version of a classic saastr",
]
rows = [json.loads(line) for line in GEN.read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row["arm"] == "instruct":
        continue
    text = row["answer"]
    if "t.co" in text or "@jasonlk" in text or "pic.twitter" in text:
        print("SOCIAL", row["arm"], row["id"])
        for line in text.splitlines():
            if "t.co" in line or "@jasonlk" in line or "twitter" in line or re.search(r"20\d\d", line):
                print(" ", line[:240])
for phrase in PHRASES:
    print("PHRASE", phrase)
    for row in rows:
        if row["arm"] == "instruct":
            continue
        flat = " ".join(re.findall(r"[A-Za-z']+", row["answer"].lower()))
        at = flat.find(phrase)
        if at < 0:
            continue
        print(row["arm"], row["id"], flat[max(0, at - 80):at + len(phrase) + 80])
    for line in TRAIN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task"] != "complete_article":
            continue
        flat = " ".join(re.findall(r"[A-Za-z']+", row["output"].lower()))
        at = flat.find(phrase)
        if at < 0:
            continue
        print(" source", row["source_document_id"], flat[max(0, at - 60):at + len(phrase) + 70])
        break
