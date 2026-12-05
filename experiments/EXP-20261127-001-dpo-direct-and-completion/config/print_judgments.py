import json
from collections import defaultdict
from pathlib import Path

rows = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("record_type") == "generation"]
scored = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by_score = {(row["arm"], row["prompt_id"]): row for row in scored}
arms = defaultdict(list)
for row in rows:
    arms[row["arm"]].append(row)
for arm, group in arms.items():
    unfinished = [row for row in group if row["judge_unfinished"]]
    cap = [row for row in group if row.get("token_cap")]
    frag = sum(row["intentional_sentence_fragment"] for row in group)
    unconv = sum(row["legitimate_unconventional_ending"] for row in group)
    interrupted = sum(row["clearly_interrupted_sentence"] for row in group)
    unresolved = sum(row["unresolved_substantive_argument"] for row in group)
    contra = sum(row["contradictory_reasoning"] for row in group)
    messy = sum(row["disorganized_or_incoherent"] for row in group)
    extra = sum(row["excessive_or_redundant_continuation"] for row in group)
    complete = sum(row["complete_substantive_thought"] for row in group)
    punct = 0
    disagree = 0
    for row in group:
        final = by_score.get((arm, row["prompt_id"]), {}).get("sentence_final")
        if final is True:
            punct += 1
        if final is True and row["judge_unfinished"]:
            disagree += 1
        if final is False and not row["judge_unfinished"]:
            disagree += 1
    print(arm, "n", len(group), "unfinished", len(unfinished), "interrupted", interrupted, "unresolved", unresolved, "fragment", frag, "unconv", unconv, "complete", complete, "contra", contra, "messy", messy, "redundant", extra, "cap", len(cap), "sentence_final", punct, "punctuation_disagreement", disagree)
