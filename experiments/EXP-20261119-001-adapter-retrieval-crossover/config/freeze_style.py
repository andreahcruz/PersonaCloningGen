"""Freeze two train-only style excerpts. Does not generate."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[A-Za-z0-9']+")
held = set()
for name in ("FROZEN_SCREENING_TOPICS.jsonl", "FROZEN_CONFIRMATION_TOPICS.jsonl"):
    for line in (EXP / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            held.add(json.loads(line)["group_id"])
ledger = {}
for line in (ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        if row.get("source") == "blog":
            ledger[row["id"]] = row
cleaned = {}
for index, line in enumerate((ROOT / "data/cleaned/jasonlemkin_blog.jsonl").read_text(encoding="utf-8").splitlines(), start=1):
    if line.strip():
        cleaned[index] = json.loads(line)
cands = []
for line in (ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row["group_id"] in held:
        continue
    source = ledger.get(row["id"])
    if not source or not source.get("source_line"):
        continue
    tokens = WORD.findall(cleaned[int(source["source_line"])].get("content") or "")
    excerpt = " ".join(tokens[:160])
    if not (500 <= len(tokens) <= 1800):
        continue
    if sum(any(ch.isdigit() for ch in token) for token in tokens[:160]) >= 4:
        continue
    digest = hashlib.sha256(f"style-v1|{row['id']}".encode()).hexdigest()
    cands.append((row["stratum"], digest, row, tokens))
chosen = []
for stratum in ("dear_saastr", "conventional"):
    pool = sorted((item for item in cands if item[0] == stratum), key=lambda item: item[1])
    row, tokens = pool[0][2], pool[0][3]
    chosen.append({
        "id": row["id"],
        "group_id": row["group_id"],
        "stratum": row["stratum"],
        "title": row["title"],
        "words": 160,
        "text": " ".join(tokens[:160]),
    })
(EXP / "FROZEN_STYLE_EXEMPLARS.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
for item in chosen:
    print(item["stratum"], item["id"], item["title"][:90])
