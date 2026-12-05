"""Freeze one unique-document topic-conditioned file. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
JOURNAL = EXP / "raw" / "label_journal.jsonl"
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
POOL = 1654
SESSION_ROUNDUPS = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}
ACCEPTED = {"reused_candidate", "accepted_original", "accepted_after_one_correction"}
SEED = 42
GATE_POSTS = 500
GATE_TOKENS = 75000


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    from pilot_contract import canonical
    from transformers import AutoTokenizer

    if sha256_file(CHECKPOINT) != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    journal = list(read_jsonl(JOURNAL))
    if len(journal) != POOL or len({row["source_document_id"] for row in journal}) != POOL:
        raise RuntimeError(f"label journal is incomplete: {len(journal)} of {POOL}")
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9

    def encode(row: dict) -> dict | None:
        try:
            coded = canonical(tokenizer, row)
        except AssertionError:
            return None
        return coded

    social = []
    rejected_long = []
    noise = Counter()
    decisions = Counter(row["decision"] for row in journal)
    for item in journal:
        if item["decision"] not in ACCEPTED:
            continue
        source = admitted[item["source_document_id"]]
        if source["body_sha256"] != item["body_sha256"] or source["split"] != "train":
            raise RuntimeError(f"admitted body changed for {item['source_document_id']}")
        row = {
            "source_document_id": item["source_document_id"],
            "source": item["source"],
            "group_id": item["group_id"],
            "split": "train",
            "task": "complete_short",
            "instruction": item["instruction"],
            "input": "",
            "output": source["body"].strip(),
            "decision": item["decision"],
            "tier": item.get("tier"),
            "disclosed_noise": bool(item.get("disclosed_noise", True)),
            "human_approved": False,
            "content_class": item["content_class"],
            "provenance": item["provenance"],
        }
        coded = encode(row)
        if coded is None:
            rejected_long.append(item["source_document_id"])
            continue
        row["sequence_tokens"] = len(coded["input_ids"])
        row["supervised_tokens"] = coded["supervised"]
        social.append(row)
        if row["decision"] == "reused_candidate" and not row["disclosed_noise"]:
            noise["reused_audited"] += 1
        elif row["decision"] == "reused_candidate":
            noise["reused_automatic"] += 1
        elif row["decision"] == "accepted_original":
            noise["new_original"] += 1
        else:
            noise["new_one_correction"] += 1

    blogs = []
    for source_id, source in admitted.items():
        if source.get("split") != "train" or source.get("source") != "blog" or source_id in SESSION_ROUNDUPS:
            continue
        instruction = source.get("instruction") or ""
        if not instruction.startswith("Write a blog post in the style of Jason Lemkin about: "):
            continue
        row = {
            "source_document_id": source_id,
            "source": "blog",
            "group_id": source["group_id"],
            "split": "train",
            "task": "complete_article",
            "instruction": instruction,
            "input": "",
            "output": source["body"].strip(),
            "decision": "publication_title",
            "disclosed_noise": False,
            "human_approved": False,
            "provenance": "admitted publication title",
        }
        coded = encode(row)
        if coded is None:
            rejected_long.append(source_id)
            continue
        row["sequence_tokens"] = len(coded["input_ids"])
        row["supervised_tokens"] = coded["supervised"]
        blogs.append(row)

    validation_pool = []
    for source_id, source in admitted.items():
        if source.get("split") != "validation" or source.get("source") != "blog":
            continue
        instruction = source.get("instruction") or ""
        if not instruction.startswith("Write a blog post in the style of Jason Lemkin about: "):
            continue
        row = {
            "source_document_id": source_id,
            "source": "blog",
            "group_id": source["group_id"],
            "split": "validation",
            "task": "complete_article",
            "instruction": instruction,
            "input": "",
            "output": source["body"].strip(),
            "decision": "publication_title",
            "provenance": "existing validation split, eval loss only",
        }
        coded = encode(row)
        if coded is None:
            continue
        row["sequence_tokens"] = len(coded["input_ids"])
        row["supervised_tokens"] = coded["supervised"]
        validation_pool.append(row)
    validation = random.Random(SEED).sample(sorted(validation_pool, key=lambda row: row["source_document_id"]), 16)

    train = blogs + social
    random.Random(SEED).shuffle(train)
    families = defaultdict(set)
    for row in train:
        families[row["source"]].add(row["group_id"])
    supervised = Counter()
    for row in train:
        supervised[row["source"]] += row["supervised_tokens"]
    social_tokens = supervised["linkedin"] + supervised["x"]
    social_docs = sum(1 for row in train if row["source"] != "blog")
    gate = social_docs >= GATE_POSTS and social_tokens >= GATE_TOKENS
    census = {
        "status": "PASS" if gate else "GATE_FAIL",
        "gate": {
            "minimum_social_posts": GATE_POSTS,
            "minimum_social_supervised_tokens": GATE_TOKENS,
            "social_posts": social_docs,
            "social_supervised_tokens": social_tokens,
            "passed": gate,
        },
        "documents": len(train),
        "by_source": dict(Counter(row["source"] for row in train)),
        "families_by_source": {source: len(ids) for source, ids in families.items()},
        "supervised_tokens_by_source": dict(supervised),
        "sequence_tokens": sum(row["sequence_tokens"] for row in train),
        "supervised_tokens": sum(supervised.values()),
        "token_share_by_source": {
            source: supervised[source] / sum(supervised.values()) for source in supervised
        },
        "label_decisions": dict(decisions),
        "noise": dict(noise),
        "over_context": rejected_long,
        "validation_documents": [row["source_document_id"] for row in validation],
        "optimizer_steps_expected": (len(train) + 15) // 16,
        "seed": SEED,
        "duplicate_documents": len(train) - len({row["source_document_id"] for row in train}),
        "candidates_outside_pool_not_trained": 28,
        "noise_statement": "Audited reused topics are the only social labels without a disclosed-noise flag. Automatic reused topics and every newly generated topic are unaudited. The 92 percent fresh-audit rate does not identify which of those rows are wrong.",
    }
    if census["duplicate_documents"]:
        raise RuntimeError("training file repeated a document")
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in train) + "\n"
    path = EXP / "config" / "train_rows.jsonl"
    path.write_text(text, encoding="utf-8")
    val_path = EXP / "config" / "validation_rows.jsonl"
    val_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in validation) + "\n", encoding="utf-8")
    census["train_rows_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    schedule = {
        "frozen_before_training": True,
        "epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "optimizer_steps": census["optimizer_steps_expected"],
        "learning_rate": 1e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "max_grad_norm": 0.3,
        "optim": "adamw_8bit",
        "seed": SEED,
        "max_length": 16384,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0,
        "loss": "assistant-only token-mean cross-entropy",
        "base": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        "visit_order": "shuffled once with seed 42, then sequential so the last partial window is included",
    }
    (EXP / "config" / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "dataset.json").write_text(json.dumps(census, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": census["status"], "gate": census["gate"], "by_source": census["by_source"], "supervised_tokens_by_source": census["supervised_tokens_by_source"]}, indent=2))


if __name__ == "__main__":
    main()
