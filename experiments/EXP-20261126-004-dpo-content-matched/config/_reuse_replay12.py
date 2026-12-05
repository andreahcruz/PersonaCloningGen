"""Append the 16 replay step-12 drafts that the earlier run already stored."""
import json
from pathlib import Path

ROOT = Path(".")
EXP = ROOT / "experiments/EXP-20261126-004-dpo-content-matched"
PRIOR = ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/generations.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
out = EXP / "raw" / "generations.jsonl"
have = set()
for line in out.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        have.add((row["arm"], row["prompt_id"]))
topics = {}
for line in TOPICS.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("stage") == "development" and row.get("condition") == "p0":
        topics[row["prompt_id"]] = row
added = 0
with out.open("a", encoding="utf-8") as handle:
    for line in PRIOR.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") != "replay_step12" or ("replay_step12", row["prompt_id"]) in have:
            continue
        topic = topics[row["prompt_id"]]
        rebuilt = f"Write a blog post in the style of Jason Lemkin about: {topic['title']}"
        if int(row["seed"]) != int(topic["seed"]) or topic["instruction"] != rebuilt:
            raise SystemExit(f"reuse mismatch {row['prompt_id']}")
        if row.get("generated_tokens") is None or row.get("hit_max_new_tokens") is None:
            raise SystemExit(f"missing stop fields {row['prompt_id']}")
        record = {
            "arm": "replay_step12",
            "prompt_id": topic["prompt_id"],
            "source_id": topic["id"],
            "group_id": topic["group_id"],
            "stratum": topic["stratum"],
            "seed": topic["seed"],
            "title": topic["title"],
            "prompt_form": "stored_development_instruction_chat",
            "reused_from": "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/generations.jsonl",
            "reused_arm": "replay_step12",
            "answer": row["answer"],
            "instruction": topic["instruction"],
            "generated_tokens": row["generated_tokens"],
            "hit_max_new_tokens": row["hit_max_new_tokens"],
            "stop_reason": None,
            "latency_seconds": row.get("latency_seconds"),
            "incomplete": False,
            "error": None,
        }
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        added += 1
print("added", added)
