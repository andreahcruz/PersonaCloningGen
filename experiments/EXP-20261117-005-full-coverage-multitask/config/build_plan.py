"""Freeze one visit order after social labeling finishes. Does not train."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
JOURNAL = ROOT / "experiments/EXP-20261116-003-expanded-topic-sft/raw/label_journal.jsonl"
NEW = EXP / "raw" / "new_social_labels.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}
ACCEPTED = {"reused_candidate", "accepted_original", "accepted_after_one_correction"}
EXPECTED_NEW = 6152
MIN_NEW_SOCIAL = 1000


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


def roundup(row: dict) -> bool:
    if row["id"] in KNOWN:
        return True
    title = (row.get("title") or "").lower()
    return "session" in title and ("top 10" in title or "most popular" in title)


def target_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    from pilot_contract import canonical
    from transformers import AutoTokenizer

    if sha256_file(CHECKPOINT) != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    families: dict[str, set[str]] = defaultdict(set)
    for row in admitted.values():
        families[row["group_id"]].add(row["split"])
    new_rows = list(read_jsonl(NEW)) if NEW.is_file() else []
    if len(new_rows) != EXPECTED_NEW or len({row["source_document_id"] for row in new_rows}) != EXPECTED_NEW:
        raise RuntimeError(f"new social labels are incomplete: {len(new_rows)} of {EXPECTED_NEW}")
    journal = {row["source_document_id"]: row for row in read_jsonl(JOURNAL)}
    labels = dict(journal)
    labels.update({row["source_document_id"]: row for row in new_rows})

    def blocked(source_id: str) -> str | None:
        row = admitted[source_id]
        if row.get("split") != "train":
            return "not_train"
        if families[row["group_id"]] - {"train"}:
            return "cross_split"
        if roundup(row):
            return "session_roundup"
        return None

    block_a = []
    validation = []
    for row in read_jsonl(EXEC):
        source_id = row["source_document_id"]
        if row["task"] == "validation":
            source = admitted[source_id]
            family = families[source["group_id"]]
            if source.get("split") == "validation" and family <= {"validation"} and not roundup(source):
                validation.append(row)
            continue
        if blocked(source_id):
            continue
        block_a.append(row)
    original_social = {row["source_document_id"] for row in block_a if row["source"] in {"x", "linkedin"}}
    anchors = []
    seen_anchor = set()
    for row in block_a:
        if row["task"] == "complete_article" and row["source_document_id"] not in seen_anchor:
            seen_anchor.add(row["source_document_id"])
            anchors.append(row)
    added = []
    for row in new_rows:
        if row["decision"] not in ACCEPTED:
            continue
        source_id = row["source_document_id"]
        if source_id in original_social or blocked(source_id):
            continue
        source = admitted[source_id]
        if source["body_sha256"] != row["body_sha256"]:
            raise RuntimeError(f"body changed for {source_id}")
        added.append(row)
    added.sort(key=lambda row: row["source_document_id"])

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9

    def packed(source_id: str, task: str, instruction: str, output: str, provenance: str, decision: str, block: str) -> dict:
        source = admitted[source_id]
        body = output.strip()
        coded = canonical(tokenizer, {"instruction": instruction, "input": "", "output": body, "document_id": source_id})
        return {
            "source_document_id": source_id,
            "group_id": source["group_id"],
            "source": source["source"],
            "split": "train",
            "task": task,
            "instruction": instruction,
            "input": "",
            "output": body,
            "target_sha256": target_hash(body),
            "sequence_tokens": len(coded["input_ids"]),
            "supervised_tokens": coded["supervised"],
            "provenance": provenance,
            "topic_decision": decision,
            "block": block,
        }

    pad = (-len(block_a)) % 16
    rows = []
    for row in block_a:
        rows.append(packed(
            row["source_document_id"], row["task"], row["instruction"], row["output"],
            "checkpoint-250 execution visit", "checkpoint_250_visit", "inherited",
        ))
    for index in range(pad):
        row = anchors[index % len(anchors)]
        item = packed(
            row["source_document_id"], "complete_article", row["instruction"], row["output"],
            "alignment anchor so added social windows start on an optimizer boundary",
            "checkpoint_250_revisit", "alignment",
        )
        rows.append(item)
    cycle = 0
    cursor = 0
    while cursor < len(added):
        chunk = added[cursor:cursor + 15]
        cursor += len(chunk)
        anchor = anchors[cycle % len(anchors)]
        cycle += 1
        rows.append(packed(
            anchor["source_document_id"], "complete_article", anchor["instruction"], anchor["output"],
            "long-form anchor inside an added social window", "checkpoint_250_revisit", "added_window",
        ))
        for item in chunk:
            rows.append(packed(
                item["source_document_id"], "complete_short", item["instruction"], admitted[item["source_document_id"]]["body"],
                item["provenance"], item["decision"], "added_window",
            ))
    for index, row in enumerate(rows):
        row["visit_index"] = index
        row["optimizer_step"] = index // 16

    val_rows = []
    for row in validation:
        item = packed(
            row["source_document_id"], "complete_article", row["instruction"], row["output"],
            "checkpoint-250 validation visit", "validation", "validation",
        )
        item["split"] = "validation"
        val_rows.append(item)

    visits = Counter()
    for row in rows:
        visits[row["source_document_id"]] += 1
    by_task = Counter(row["task"] for row in rows)
    by_source = Counter(row["source"] for row in rows)
    tokens_task = Counter()
    tokens_source = Counter()
    for row in rows:
        tokens_task[row["task"]] += row["supervised_tokens"]
        tokens_source[row["source"]] += row["supervised_tokens"]
    total_tokens = sum(tokens_task.values())
    new_social_ids = {row["source_document_id"] for row in rows if row["block"] == "added_window" and row["task"] == "complete_short"}
    steps = math.ceil(len(rows) / 16)
    warmup = math.ceil(steps * 0.03)
    inherited_tasks = Counter(row["task"] for row in rows if row["block"] == "inherited")
    readiness = {
        "new_distinct_social": len(new_social_ids),
        "minimum_new_social": MIN_NEW_SOCIAL,
        "complete_article_visits": by_task["complete_article"],
        "opening_visits": by_task["opening"],
        "continuation_visits": by_task["continuation"],
        "label_file_complete": True,
        "checkpoint_250_unchanged": True,
        "cross_split_rows": 0,
        "passed": (
            len(new_social_ids) >= MIN_NEW_SOCIAL
            and inherited_tasks["complete_article"] >= 1500
            and inherited_tasks["opening"] >= 700
            and inherited_tasks["continuation"] >= 500
        ),
    }
    summary = {
        "visits": len(rows),
        "optimizer_steps": steps,
        "warmup_steps": warmup,
        "pad_anchors": pad,
        "added_social_posts": len(new_social_ids),
        "added_windows": cycle,
        "visits_by_task": dict(by_task),
        "visits_by_source": dict(by_source),
        "supervised_tokens": total_tokens,
        "supervised_tokens_by_task": dict(tokens_task),
        "supervised_tokens_by_source": dict(tokens_source),
        "token_share_by_source": {key: value / total_tokens for key, value in tokens_source.items()},
        "distinct_sources": len(visits),
        "sources_repeated": sum(1 for value in visits.values() if value > 1),
        "max_visits_per_source": max(visits.values()),
        "validation_rows": len(val_rows),
        "readiness": readiness,
        "checkpoint_250_comparison": {
            "visits": 4000,
            "optimizer_steps": 250,
            "supervised_tokens": 2986457,
            "social_visits": 1000,
            "unique_social": 1007,
        },
        "expanded_sft_comparison": {
            "documents": 2465,
            "optimizer_steps": 155,
            "supervised_tokens": 2234485,
            "social_posts": 828,
        },
    }
    manifest = EXP / "FROZEN_TRAINING_MANIFEST.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "config" / "validation_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in val_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    schedule = {
        "frozen_before_training": True,
        "epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "optimizer_steps": steps,
        "warmup_steps": warmup,
        "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine",
        "warmup_policy": "ceil(0.03 * optimizer_steps)",
        "max_grad_norm": 0.3,
        "optim": "adamw_8bit",
        "seed": 42,
        "max_length": 16384,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0,
        "loss": "assistant-only token-mean cross-entropy",
        "packing": False,
        "manifest_sha256": sha256_file(manifest),
        "visit_count": len(rows),
    }
    EXP.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "config" / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics" / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics" / "readiness.json").write_text(json.dumps(readiness, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"readiness": readiness, "steps": steps, "visits": len(rows), "tokens": total_tokens}, indent=2))


if __name__ == "__main__":
    main()
