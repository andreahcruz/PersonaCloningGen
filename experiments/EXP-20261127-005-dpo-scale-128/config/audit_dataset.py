"""Audit the frozen 128 triples. Does not train or generate."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PAIR_FILES = [
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_checkpoint250.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/selected_extra.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_a.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_b.jsonl",
    ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261127-002-dpo-controlled-termination/raw/pairs.jsonl",
]
KEYWORDS = (
    ("fundraising", ("fundrais", "series a", "series b", "venture", "investor")),
    ("sales", ("sales", "quota", "pipeline", " cro", "vp of sales")),
    ("hiring", ("hire", "hiring", "recruit")),
    ("customer_success", ("customer success", "churn", "renewal")),
    ("ai", (" ai", "openai", "gpt")),
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def topic_bucket(title: str) -> str:
    text = f" {title.lower()} "
    for name, keys in KEYWORDS:
        if any(key in text for key in keys):
            return name
    return "other"


def quantiles(values: list[float]) -> dict:
    ordered = sorted(values)
    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]
    return {"n": len(values), "min": ordered[0], "p50": statistics.median(values), "p90": at(0.9), "max": ordered[-1]}


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261126-006-dpo-memory-optimization/config"))
    from probe import pack
    sys.path.insert(0, str(ROOT))
    from host_finetune.voice_distance import (
        PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
    )
    pairs = list(read_jsonl(EXP / "raw" / "pairs.jsonl"))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    chosen_tokens, rejected_tokens, ratios = [], [], []
    truncated_chosen = truncated_rejected = chosen_eot = rejected_eot = 0
    style_chosen, style_rejected, persp_chosen, persp_rejected = [], [], [], []
    for row in pairs:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
        )
        chosen = pack(tokenizer, prompt, row["chosen"], 5137)
        rejected = pack(tokenizer, prompt, row["rejected"], 5137)
        chosen_n = chosen["tokens"] - chosen["prompt_len"]
        rejected_n = rejected["tokens"] - rejected["prompt_len"]
        chosen_tokens.append(chosen_n)
        rejected_tokens.append(rejected_n)
        ratios.append(chosen_n / rejected_n)
        truncated_chosen += int(chosen["truncated"])
        truncated_rejected += int(rejected["truncated"])
        chosen_eot += int(chosen["ends_with_eot"])
        rejected_eot += int(rejected["ends_with_eot"])
        style_chosen.append(style_distance(row["chosen"], style))
        style_rejected.append(style_distance(row["rejected"], style))
        persp_chosen.append(style_distance(row["chosen"], perspective))
        persp_rejected.append(style_distance(row["rejected"], perspective))
    prior = {}
    for path in PAIR_FILES:
        if path.exists():
            for row in read_jsonl(path):
                if row.get("id"):
                    prior.setdefault(row["id"], []).append(path.parent.parent.name)
    sft_ids = {row.get("source_document_id") for row in read_jsonl(SFT) if row.get("source") == "blog" and row.get("admission") == "admitted"}
    held_groups = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"}:
            held_groups.add(row.get("group_id"))
    val_test_groups = set()
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog" and row.get("disposition") == "admitted" and row.get("split") in {"validation", "test"}:
            if row.get("group_id") not in held_groups:
                val_test_groups.add(row.get("group_id"))
    selected_groups = {row["group_id"] for row in pairs}
    record = {
        "unique_articles": len({row["id"] for row in pairs}),
        "unique_families": len(selected_groups),
        "in_checkpoint250_blog_sft": sum(row["in_checkpoint250_blog_sft"] for row in pairs),
        "absent_from_checkpoint250_blog_sft": sum(not row["in_checkpoint250_blog_sft"] for row in pairs),
        "overlap_historical_dpo_ids": sum(row["id"] in prior for row in pairs),
        "historical_experiments": sorted({name for row in pairs for name in prior.get(row["id"], [])}),
        "format": dict(Counter(row["format"] for row in pairs)),
        "length_bin": dict(Counter(row["length_bin"] for row in pairs)),
        "period_bin": dict(Counter(row["period_bin"] for row in pairs)),
        "keyword_topic_descriptive_only": dict(Counter(topic_bucket(row["title"]) for row in pairs)),
        "chosen_completion_tokens": quantiles(chosen_tokens),
        "rejected_completion_tokens": quantiles(rejected_tokens),
        "chosen_to_rejected_token_ratio": quantiles(ratios),
        "rejection_stop_reasons": dict(Counter(row["rejection_stop_reason"] for row in pairs)),
        "rejection_origin": dict(Counter(row["rejection_origin"] for row in pairs)),
        "chosen_truncated_at_5137": truncated_chosen,
        "rejected_truncated_at_5137": truncated_rejected,
        "chosen_ends_with_eot": chosen_eot,
        "rejected_ends_with_eot": rejected_eot,
        "mean_style_chosen": round(sum(style_chosen) / len(style_chosen), 4),
        "mean_style_rejected": round(sum(style_rejected) / len(style_rejected), 4),
        "mean_perspective_chosen": round(sum(persp_chosen) / len(persp_chosen), 4),
        "mean_perspective_rejected": round(sum(persp_rejected) / len(persp_rejected), 4),
        "validation_or_test_families_outside_dev_and_confirmation_keys": len(val_test_groups - selected_groups),
        "gold_file_opened": False,
        "note": "Most selected articles can already have been seen in checkpoint 250 SFT. Keyword topics are descriptive. Validation and test family counts do not prove an unseen source family, and the 30-topic gold file was not opened.",
    }
    (EXP / "metrics" / "dataset_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
