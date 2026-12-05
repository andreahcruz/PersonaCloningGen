"""Freeze the blog-only visit file. Does not train."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
VISITS = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}
PATTERN = (
    "complete_article", "complete_article", "opening", "complete_article", "continuation",
    "complete_article", "opening", "complete_article", "complete_article", "continuation",
    "complete_article", "opening", "complete_article", "continuation", "complete_article", "opening",
)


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
    if row.get("id") in KNOWN:
        return True
    title = (row.get("title") or "").lower()
    return "session" in title and ("top 10" in title or "most popular" in title)


def rank(salt: str, source_id: str) -> str:
    return hashlib.sha256(f"{salt}|{source_id}".encode()).hexdigest()


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config"))
    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    from host_finetune.relabel_continuations import previous_quote, render_instruction
    from pilot_contract import canonical
    from repair import derive
    from transformers import AutoTokenizer

    if sha256_file(CHECKPOINT) != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    bodies = {}
    for row in read_jsonl(ADMITTED):
        if row.get("source") == "blog":
            bodies[row["id"]] = row
    blogs = []
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("disposition") != "admitted" or row.get("reasons") or roundup(row):
            continue
        source = bodies[row["id"]]
        if source["body_sha256"] != row["body_sha256"]:
            raise RuntimeError(f"body hash changed for {row['id']}")
        blogs.append(row)
    blogs.sort(key=lambda row: row["id"])
    if len({row["id"] for row in blogs}) != len(blogs):
        raise RuntimeError("duplicate blog id")
    seen = {
        row["source_document_id"]
        for row in read_jsonl(VISITS)
        if row.get("task") == "complete_article"
    }
    spans = {}
    for row in blogs:
        body = bodies[row["id"]]["body"]
        derived = derive(body)
        spans[row["id"]] = {task: (start, end) for task, start, end in derived}
    opening_ids = [row["id"] for row in sorted(blogs, key=lambda item: rank("opening", item["id"])) if "opening" in spans[row["id"]]]
    continuation_ids = [row["id"] for row in sorted(blogs, key=lambda item: rank("continuation", item["id"])) if "continuation" in spans[row["id"]]]
    opening_ids = opening_ids[: int(len(blogs) * 0.5 + 0.5)]
    continuation_ids = continuation_ids[: int(len(blogs) * 0.375 + 0.5)]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9
    by_id = {row["id"]: row for row in blogs}

    def make(source_id: str, task: str) -> dict | None:
        meta = by_id[source_id]
        source = bodies[source_id]
        body = source["body"]
        if task == "complete_article":
            instruction = meta["instruction"]
            output = body.strip()
        else:
            start, end = spans[source_id][task]
            output = body[start:end].strip()
            if task == "opening":
                instruction = render_instruction("blog", meta["topic"], "", True)
            else:
                instruction = render_instruction("blog", meta["topic"], previous_quote(body[:start].rstrip()), False)
        try:
            coded = canonical(tokenizer, {"instruction": instruction, "input": "", "output": output, "document_id": source_id})
        except AssertionError:
            return None
        if len(coded["input_ids"]) > 16384:
            return None
        return {
            "source_document_id": source_id,
            "group_id": meta["group_id"],
            "split": meta["split"],
            "source": "blog",
            "task": task,
            "instruction": instruction,
            "input": "",
            "output": output,
            "target_sha256": hashlib.sha256(output.encode()).hexdigest(),
            "body_sha256": meta["body_sha256"],
            "sequence_tokens": len(coded["input_ids"]),
            "supervised_tokens": coded["supervised"],
            "historical_split": meta["split"],
            "seen_as_complete_by_checkpoint_250": source_id in seen,
        }

    queues = {
        "complete_article": [make(row["id"], "complete_article") for row in blogs],
        "opening": [make(source_id, "opening") for source_id in opening_ids],
        "continuation": [make(source_id, "continuation") for source_id in continuation_ids],
    }
    dropped = {task: sum(item is None for item in items) for task, items in queues.items()}
    for task, items in queues.items():
        queues[task] = [item for item in items if item is not None]
    cursors = Counter()
    rows = []
    while any(cursors[task] < len(queues[task]) for task in queues):
        for task in PATTERN:
            if cursors[task] >= len(queues[task]):
                continue
            rows.append(queues[task][cursors[task]])
            cursors[task] += 1
    for index, row in enumerate(rows):
        row["visit_index"] = index
        row["optimizer_step"] = index // 16
    steps = math.ceil(len(rows) / 16)
    warmup = math.ceil(steps * 0.03)
    tokens = Counter()
    for row in rows:
        tokens[row["task"]] += row["supervised_tokens"]
    manifest = EXP / "FROZEN_TRAINING_MANIFEST.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    coverage = EXP / "BLOG_COVERAGE_MANIFEST.jsonl"
    task_of = defaultdict(list)
    for row in rows:
        task_of[row["source_document_id"]].append(row["task"])
    with coverage.open("w", encoding="utf-8") as handle:
        for row in blogs:
            handle.write(json.dumps({
                "id": row["id"],
                "group_id": row["group_id"],
                "historical_split": row["split"],
                "body_sha256": row["body_sha256"],
                "title": row["title"],
                "chat_tokens_complete": row.get("tokens"),
                "tasks": task_of[row["id"]],
                "seen_as_complete_by_checkpoint_250": row["id"] in seen,
            }, ensure_ascii=False) + "\n")
    schedule = {
        "frozen_before_training": True,
        "epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "optimizer_steps": steps,
        "warmup_steps": warmup,
        "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_8bit",
        "seed": 42,
        "max_length": 16384,
        "packing": False,
        "visit_count": len(rows),
        "manifest_sha256": sha256_file(manifest),
        "eligible_blogs": len(blogs),
        "dropped_contract": dropped,
        "supervised_tokens": sum(tokens.values()),
        "supervised_tokens_by_task": dict(tokens),
        "visits_by_task": dict(Counter(row["task"] for row in rows)),
        "blogs_unseen_as_complete_by_checkpoint_250": sum(row["id"] not in seen for row in blogs),
        "historical_split_counts": dict(Counter(row["split"] for row in blogs)),
    }
    (EXP / "config/schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    (EXP / "metrics/readiness.json").write_text(json.dumps({
        "passed": steps > 0 and dropped["complete_article"] == 0 and len(queues["complete_article"]) == len(blogs),
        "eligible_blogs": len(blogs),
        "optimizer_steps": steps,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(schedule, indent=2))


if __name__ == "__main__":
    main()
