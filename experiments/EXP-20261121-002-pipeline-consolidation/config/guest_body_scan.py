"""Full-body guest markers on the 262 question-titled Dear SaaStr articles."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
DEAR = EXP / "raw/dear_saastr_question_titles.jsonl"
SPEAKER = re.compile(r"(?m)^([A-Z][a-z]+ [A-Z][a-z]+):\s")
GUEST = re.compile(r"(?i)\b(?:guest post|guest author|guest article|transcript|interview with|fireside)\b")
QUOTE_NAME = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+ (?:said|says|told me|explained|shared)\b")

articles = {}
for line in MANIFEST.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("task") == "complete_article":
        articles.setdefault(row["source_document_id"], row["output"])
rows = [json.loads(line) for line in DEAR.read_text(encoding="utf-8").splitlines()]
hits = {"guest_or_interview_phrase": 0, "speaker_labels": 0, "named_speech_verb": 0, "any": 0, "missing_body": 0}
for row in rows:
    body = articles.get(row["id"])
    if not body:
        hits["missing_body"] += 1
        continue
    flags = {
        "guest_or_interview_phrase": bool(GUEST.search(body)),
        "speaker_labels": len(set(SPEAKER.findall(body))) >= 2,
        "named_speech_verb": bool(QUOTE_NAME.search(body)),
    }
    for key, value in flags.items():
        hits[key] += int(value)
    hits["any"] += int(any(flags.values()))
hits["articles"] = len(rows)
hits["survive_these_body_filters"] = len(rows) - hits["missing_body"] - hits["any"]
print(json.dumps(hits, indent=2))
