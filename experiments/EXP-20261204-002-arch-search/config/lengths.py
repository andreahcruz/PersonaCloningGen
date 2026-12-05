"""Author-post length distributions for the generation budget.

Counts the target post itself: words, characters, and Llama 3.2 tokens.
Does not modify the corpus.
"""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct", local_files_only=True)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    buckets = {medium: {"words": [], "chars": [], "tokens": []} for medium in ("blog", "linkedin", "x")}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            medium = row.get("source")
            if medium not in buckets:
                continue
            body = (row.get("body") or "").strip()
            if not body:
                continue
            buckets[medium]["words"].append(len(body.split()))
            buckets[medium]["chars"].append(len(body))
            buckets[medium]["tokens"].append(len(tokenizer(body, add_special_tokens=False)["input_ids"]))
    report = {
        "tokenizer": "unsloth/Llama-3.2-3B-Instruct",
        "eos_token_id": tokenizer.eos_token_id,
        "eos_token": tokenizer.eos_token,
        "eot_id": eot,
        "mediums": {},
    }
    for medium, columns in buckets.items():
        report["mediums"][medium] = {
            "n": len(columns["words"]),
            **{
                name: {
                    "p50": percentile(values, 0.50),
                    "p75": percentile(values, 0.75),
                    "p90": percentile(values, 0.90),
                    "p99": percentile(values, 0.99),
                    "max": max(values) if values else 0,
                }
                for name, values in columns.items()
            },
        }
    destination = EXP / "metrics/length_distributions.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
