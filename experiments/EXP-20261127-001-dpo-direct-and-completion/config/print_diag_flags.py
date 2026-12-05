import json
from pathlib import Path
rows = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row.get("record_type") != "diagnostic" or row.get("consistency_repeat"):
        continue
    flags = {key: row[key] for key in (
        "complete_substantive_thought", "intentional_sentence_fragment", "legitimate_unconventional_ending",
        "clearly_interrupted_sentence", "unresolved_substantive_argument", "contradictory_reasoning",
        "disorganized_or_incoherent", "excessive_or_redundant_continuation", "judge_unfinished",
    )}
    print(row["kind"], flags)
