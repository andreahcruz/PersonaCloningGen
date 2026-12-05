"""Count the executed checkpoint-250 dataset and re-tokenize it."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
from pilot_contract import canonical  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main() -> None:
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    train = rows[:4000]
    rest = rows[4000:]
    digest = hashlib.sha256()
    out = EXP / "FROZEN_EXECUTION_TRAIN.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines[:4000]:
            handle.write(line + "\n")
            digest.update((line + "\n").encode())
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)
    tokenizer.model_max_length = 10**9
    mismatches = []
    supervised = 0
    for row in train:
        coded = canonical(tokenizer, {"instruction": row["instruction"], "input": row.get("input") or "", "output": row["output"]})
        supervised += coded["supervised"]
        if coded["supervised"] != row["supervised_tokens"] or len(coded["input_ids"]) != row["tokens"]:
            mismatches.append(row["id"])
            if len(mismatches) > 5:
                break
    report = {
        "rows": len(rows),
        "train_rows": len(train),
        "held_out_of_training_rows": len(rest),
        "held_out_splits": dict(Counter(row.get("split") for row in rest)),
        "train_tasks": {f"{source}|{task}": count for (source, task), count in Counter((row["source"], row["task"]) for row in train).items()},
        "train_splits": dict(Counter(row.get("split") for row in train)),
        "stored_supervised_tokens": sum(row["supervised_tokens"] for row in train),
        "retokenized_supervised_tokens": supervised,
        "token_mismatches": mismatches,
        "train_manifest_sha256": digest.hexdigest(),
        "source_families": len({row["group_id"] for row in train}),
    }
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics/recipe_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches or supervised != 2986457:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
