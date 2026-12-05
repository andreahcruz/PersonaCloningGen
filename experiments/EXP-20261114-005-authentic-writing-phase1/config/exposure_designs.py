"""Exact visit and token accounting for two complete-document designs.

Reads the checkpoint-250 execution file and the admitted task pool.
Does not write a training set and does not start a run.
"""
from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP010 = ROOT / "experiments/EXP-20261111-010-multitask-training"
EXEC = EXP010 / "config/execution_dataset.jsonl"
POOL = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_task_pool.jsonl"
TRAIN_LOG = EXP010 / "continuations/segment-006/metrics/training.json"
OUT = Path(__file__).resolve().parents[1] / "metrics" / "exposure_designs.json"
SEED = 42
MICRO = 16


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def family(rows: list[dict]) -> dict:
    return {
        "visits": len(rows),
        "unique_source_documents": len({row["source_document_id"] for row in rows}),
        "unique_group_ids": len({row["group_id"] for row in rows}),
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
    }


def main() -> None:
    train = [row for row in read_jsonl(EXEC) if row.get("split") == "train"]
    by_task = defaultdict(list)
    by_source = defaultdict(list)
    for row in train:
        by_task[row["task"]].append(row)
        by_source[row["source_document_id"]].append(row)

    complete = {row["source_document_id"]: row for row in by_task["complete_article"]}
    auxiliary_only = []
    for source_id, rows in by_source.items():
        tasks = {row["task"] for row in rows}
        if "complete_article" not in tasks and any(task in tasks for task in ("opening", "continuation")):
            auxiliary_only.append(source_id)

    pool_complete = {}
    for row in read_jsonl(POOL):
        if row.get("task") == "complete_article" and row.get("split", "train") == "train":
            pool_complete[row["source_document_id"]] = row
    # The pool file may not carry split. Fall back to every complete_article row.
    if len(pool_complete) < len(auxiliary_only):
        pool_complete = {}
        for row in read_jsonl(POOL):
            if row.get("task") == "complete_article":
                pool_complete.setdefault(row["source_document_id"], row)

    restored = []
    missing = []
    for source_id in sorted(auxiliary_only):
        row = pool_complete.get(source_id)
        if row is None:
            missing.append(source_id)
            continue
        restored.append(row)

    article_rows = list(complete.values()) + restored
    social = {
        "x": [row for row in by_task["complete_short"] if row["source"] == "x"],
        "linkedin": [row for row in by_task["complete_short"] if row["source"] == "linkedin"],
    }
    once = article_rows + social["x"] + social["linkedin"]

    order = article_rows[:]
    random.Random(SEED).shuffle(order)
    extra_needed = 4000 - len(once)
    extra = [order[index % len(order)] for index in range(extra_needed)]
    repeated_ids = {row["source_document_id"] for row in extra}

    def pack(rows: list[dict]) -> dict:
        by_format = defaultdict(list)
        for row in rows:
            by_format[row["source"]].append(row)
        visits = defaultdict(int)
        for row in rows:
            visits[row["source_document_id"]] += 1
        repeat_hist = defaultdict(int)
        for count in visits.values():
            repeat_hist[count] += 1
        return {
            "visits": len(rows),
            "optimizer_steps": len(rows) // MICRO,
            "remainder_visits": len(rows) % MICRO,
            "unique_source_documents": len(visits),
            "unique_group_ids": len({row["group_id"] for row in rows}),
            "documents_repeated": sum(1 for count in visits.values() if count > 1),
            "extra_presentations": sum(count - 1 for count in visits.values()),
            "visit_histogram": {str(key): repeat_hist[key] for key in sorted(repeat_hist)},
            "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
            "by_format": {name: family(group) for name, group in sorted(by_format.items())},
        }

    # Runnable A drops the shortest X rows so the step count is exact and every article remains.
    x_sorted = sorted(social["x"], key=lambda row: (row["supervised_tokens"], row["source_document_id"]))
    dropped = x_sorted[: len(once) % MICRO]
    runnable_a = [row for row in once if row["source_document_id"] not in {item["source_document_id"] for item in dropped}]

    log = json.loads(TRAIN_LOG.read_text(encoding="utf-8"))
    steps = log.get("steps") or []
    peaks = [step.get("peak_allocated") for step in steps if step.get("peak_allocated")]
    seconds = [step.get("seconds") for step in steps if step.get("seconds")]
    lrs = [(entry.get("step"), entry.get("learning_rate")) for entry in log.get("log_history", []) if entry.get("learning_rate")]
    peak_lr = max(lrs, key=lambda item: item[1]) if lrs else None

    report = {
        "checkpoint_250_train": {
            "visits": len(train),
            "optimizer_steps": len(train) // MICRO,
            "unique_source_documents": len(by_source),
            "unique_group_ids": len({row["group_id"] for row in train}),
            "supervised_tokens": sum(row["supervised_tokens"] for row in train),
            "by_task": {name: family(group) for name, group in sorted(by_task.items())},
            "documents_with_two_visits": sum(1 for rows in by_source.values() if len(rows) == 2),
            "documents_with_three_visits": sum(1 for rows in by_source.values() if len(rows) == 3),
        },
        "restored_auxiliary_only_blogs": {
            "requested": len(auxiliary_only),
            "found_in_pool": len(restored),
            "missing": missing,
            "supervised_tokens": sum(row["supervised_tokens"] for row in restored),
        },
        "design_a_one_pass": pack(once),
        "design_a_runnable_drop_shortest_x": {
            **pack(runnable_a),
            "dropped_x": [
                {
                    "source_document_id": row["source_document_id"],
                    "group_id": row["group_id"],
                    "supervised_tokens": row["supervised_tokens"],
                }
                for row in dropped
            ],
        },
        "design_b_4000": {
            **pack(once + extra),
            "seed": SEED,
            "cycle": "shuffle the 1,630 complete articles with seed 42, then walk that order with wraparound until the visit count is 4000",
            "articles_receiving_a_second_visit": len(repeated_ids),
            "articles_seen_once": len(article_rows) - len(repeated_ids),
            "extra_article_tokens": sum(row["supervised_tokens"] for row in extra),
        },
        "checkpoint_250_measured_cost": {
            "segment_006_train_runtime_seconds": next(
                (entry.get("train_runtime") for entry in reversed(log.get("log_history", [])) if entry.get("train_runtime")),
                None,
            ),
            "segment_006_logged_steps": len(seconds),
            "segment_006_step_seconds_mean": statistics.mean(seconds) if seconds else None,
            "segment_006_step_seconds_median": statistics.median(seconds) if seconds else None,
            "segment_006_peak_allocated_bytes": max(peaks) if peaks else None,
            "logged_lr_min_step": lrs[0] if lrs else None,
            "logged_lr_max": {"step": peak_lr[0], "learning_rate": peak_lr[1]} if peak_lr else None,
            "logged_lr_final": {"step": lrs[-1][0], "learning_rate": lrs[-1][1]} if lrs else None,
            "scheduler": {
                "type": "cosine",
                "learning_rate": 0.0001,
                "warmup_steps_field": 0.03,
                "max_steps": 250,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 16,
                "weight_decay": 0.01,
                "max_grad_norm": 0.3,
                "optim": "adamw_8bit",
            },
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "a_visits": report["design_a_one_pass"]["visits"],
        "a_tokens": report["design_a_one_pass"]["supervised_tokens"],
        "a_run_steps": report["design_a_runnable_drop_shortest_x"]["optimizer_steps"],
        "a_run_tokens": report["design_a_runnable_drop_shortest_x"]["supervised_tokens"],
        "b_tokens": report["design_b_4000"]["supervised_tokens"],
        "b_by_format": report["design_b_4000"]["by_format"],
        "restored": report["restored_auxiliary_only_blogs"],
        "peak": report["checkpoint_250_measured_cost"]["segment_006_peak_allocated_bytes"],
        "step_seconds": report["checkpoint_250_measured_cost"]["segment_006_step_seconds_mean"],
        "lr_max": report["checkpoint_250_measured_cost"]["logged_lr_max"],
    }, indent=2))


if __name__ == "__main__":
    main()
