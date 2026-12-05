import json
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, ".")
from host_finetune.relabel_continuations import sentence_final

rows = [
    json.loads(line)
    for line in Path("experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
arms = [
    "checkpoint_250", "original_dpo", "replay_step12", "replay_step24",
    "optimized_896_step12", "optimized_896_step24", "full_document_step12", "full_document_step24",
]
for arm in arms:
    group = [row for row in rows if row["arm"] == arm]
    final = sum(bool(sentence_final(row["answer"])) for row in group)
    cap = sum(isinstance(row.get("generated_tokens"), int) and row["generated_tokens"] >= 2008 for row in group)
    off_cap = [row for row in group if not (isinstance(row.get("generated_tokens"), int) and row["generated_tokens"] >= 2008)]
    off_final = sum(bool(sentence_final(row["answer"])) for row in off_cap)
    print(f"{arm} sentence_final {final}/24 cap {cap}/24 sentence_final_among_non_cap {off_final}/{len(off_cap)}")
