import json
import sys
from pathlib import Path
sys.path.insert(0, ".")
from host_finetune.relabel_continuations import sentence_final

judgments = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
sources = {
    "full_document_step24": Path("experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl"),
    "content_step24": Path("experiments/EXP-20261126-004-dpo-content-matched/raw/generations.jsonl"),
}
texts = {}
for arm, path in sources.items():
    for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()):
        if row.get("arm") == arm:
            texts[(arm, row["prompt_id"])] = row.get("answer") or ""
for arm in sources:
    group = [row for row in judgments if row.get("arm") == arm]
    final_n = 0
    disagree = 0
    for row in group:
        final = bool(sentence_final(texts[(arm, row["prompt_id"])]))
        final_n += final
        if final != (not row["judge_unfinished"]):
            disagree += 1
    print(arm, "sentence_final", final_n, "disagree_with_unfinished_complement", disagree)
