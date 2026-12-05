"""Recount the failed SFT run. Does not train or generate."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP3 = ROOT / "experiments/EXP-20261201-003-mixed-sft"
OUT = Path(__file__).resolve().parents[1] / "metrics"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"


def exposure(rows: list[dict], tag: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    if tag == "authentic":
        groups["topic"] = groups.get("topic", []) * 2
    if tag == "synthetic":
        groups["synthetic_context"] = groups.get("synthetic_context", []) * 20
    if tag == "preservation":
        return groups["preservation"]
    keys = [key for key in ("preservation", "topic", "optional_context", "synthetic_context") if groups.get(key)]
    mixed = []
    index = 0
    while any(index < len(groups[key]) for key in keys):
        for key in keys:
            if index < len(groups[key]):
                mixed.append(groups[key][index])
        index += 1
    return mixed


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    authentic = [json.loads(line) for line in (EXP3 / "raw/authentic.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    synthetic = [json.loads(line) for line in (EXP3 / "raw/synthetic.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    token_by = defaultdict(int)
    examples = Counter()
    families = defaultdict(set)
    lengths = defaultdict(list)
    required = Counter()
    for row in authentic + synthetic:
        count = len(tokenizer(row["output"], add_special_tokens=False)["input_ids"]) + 1
        token_by[row["category"] + "|" + str(row.get("task") or row.get("medium"))] += count
        examples[row["category"]] += 1
        if row.get("group_id"):
            families[row["category"]].add(row["group_id"])
        lengths[row["category"]].append(count)
        required[row.get("context_condition") or "none"] += 1
    visits = {
        "authentic_200": exposure(authentic, "authentic")[:800],
        "preservation_40": exposure(authentic, "preservation")[:160],
        "synthetic_40": exposure(authentic + synthetic, "synthetic")[:160],
    }
    visit_counts = {name: dict(Counter(row["category"] for row in rows)) for name, rows in visits.items()}
    synthetic_targets = Counter(row["output"] for row in synthetic)
    dpo_tokens = Counter()
    dpo_path = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/metrics/token_exposure.json"
    if dpo_path.exists():
        payload = json.loads(dpo_path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            dpo_tokens[row.get("task_key") or "unknown"] += int(row.get("chosen_completion_tokens") or 0)
    curve = [json.loads(line) for line in (EXP3 / "metrics/train_authentic.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    report = {
        "authentic_rows": len(authentic),
        "synthetic_rows": len(synthetic),
        "unique_synthetic_targets": len(synthetic_targets),
        "examples": dict(examples),
        "families": {key: len(value) for key, value in families.items()},
        "supervised_tokens": dict(token_by),
        "context_conditions": dict(required),
        "median_answer_tokens": {key: sorted(value)[len(value) // 2] for key, value in lengths.items()},
        "visit_counts": visit_counts,
        "dpo_chosen_completion_tokens_by_task": dict(dpo_tokens),
        "authentic_loss_first": curve[0]["loss"],
        "authentic_loss_last": curve[-1]["loss"],
        "authentic_max_nvidia_used": max(row["nvidia_used_mib"] for row in curve),
        "authentic_max_reserved": max(row["peak_reserved_mib"] for row in curve),
        "authentic_max_shared_sample": max(row["shared_mib"] for row in curve),
        "eos_id_supervised": 128009,
        "tokenizer_eos": tokenizer.eos_token_id,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
