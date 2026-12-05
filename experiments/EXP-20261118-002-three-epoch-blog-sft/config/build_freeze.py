"""Freeze the three-epoch order and the small validation diagnostics.

The visit text is the one-epoch manifest. This script does not rewrite it.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
VAL_SAMPLE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = read_jsonl(SOURCE)
    if len(rows) != 3430:
        raise RuntimeError(f"expected 3430 visits, found {len(rows)}")
    order = []
    for epoch, seed in enumerate((42, 43, 44), start=1):
        indexes = list(range(len(rows)))
        random.Random(seed).shuffle(indexes)
        for position, index in enumerate(indexes):
            order.append({"epoch": epoch, "epoch_seed": seed, "source_index": index, "global_index": len(order)})
    steps = (len(order) + 15) // 16
    if steps != 644:
        raise RuntimeError(f"expected 644 steps, found {steps}")
    prompts = read_jsonl(VAL_SAMPLE)
    screen = [row for row in prompts if row["stratum"] == "dear_saastr"][::4][:4]
    screen += [row for row in prompts if row["stratum"] == "conventional"][::4][:4]
    if len(screen) != 8 or len({row["group_id"] for row in screen}) != 8:
        raise RuntimeError("screen sample is not 8 family-disjoint prompts")
    prompt_ids = {row["id"] for row in prompts}
    prompt_families = {row["group_id"] for row in prompts}
    line_of = {row["id"]: row["source_line"] for row in read_jsonl(LEDGER) if row.get("source") == "blog"}
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    pool = {"dear_saastr": [], "conventional": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "validation" or not row.get("group_id"):
            continue
        if row["id"] in prompt_ids or row["group_id"] in prompt_families:
            continue
        title = row.get("title") or ""
        body = cleaned[line_of[row["id"]]].get("content") or ""
        count = len(body.split())
        if not 150 <= count <= 450:
            continue
        kind = "dear_saastr" if title.lower().startswith("dear saastr") else "conventional"
        pool[kind].append({
            "id": row["id"],
            "group_id": row["group_id"],
            "stratum": kind,
            "title": title,
            "words": count,
            "instruction": row["instruction"],
            "output": body.strip(),
        })
    loss_rows = []
    for kind in ("dear_saastr", "conventional"):
        chosen = sorted(pool[kind], key=lambda item: hashlib.sha256(f"val-loss-v1|{item['id']}".encode()).hexdigest())[:8]
        if len(chosen) != 8:
            raise RuntimeError(f"{kind} validation-loss pool has {len(chosen)}")
        loss_rows.extend(chosen)
    (EXP / "raw").mkdir(exist_ok=True)
    (EXP / "metrics").mkdir(exist_ok=True)
    order_path = EXP / "FROZEN_EPOCH_ORDER.jsonl"
    with order_path.open("w", encoding="utf-8") as handle:
        for row in order:
            handle.write(json.dumps(row) + "\n")
    with (EXP / "FROZEN_SCREEN_SAMPLE.jsonl").open("w", encoding="utf-8") as handle:
        for row in screen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "FROZEN_VAL_LOSS.jsonl").open("w", encoding="utf-8") as handle:
        for row in loss_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    schedule = {
        "frozen_before_training": True,
        "source_manifest": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_manifest_sha256": sha256_file(SOURCE),
        "epoch_order_sha256": sha256_file(order_path),
        "visit_count_per_epoch": 3430,
        "epochs": 3,
        "epoch_seeds": [42, 43, 44],
        "ordered_visits": len(order),
        "optimizer_steps": steps,
        "warmup_steps": 20,
        "gradient_accumulation_steps": 16,
        "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine",
        "save_steps": 25,
        "generation_steps": [100, 200, 215, 300, 400, 429, 500, 600, 644],
        "epoch_boundary_steps": [215, 429, 644],
        "screen_prompts": [row["prompt_id"] for row in screen],
        "validation_loss_documents": len(loss_rows),
        "early_stop_rule": "Stop before the next segment when two consecutive screen milestones are each at least 0.05 worse than the best earlier milestone on both style and perspective, and validation loss is higher than it was at that best milestone.",
    }
    (EXP / "config/schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: schedule[key] for key in ("ordered_visits", "optimizer_steps", "warmup_steps", "generation_steps", "screen_prompts", "validation_loss_documents")}, indent=2))


if __name__ == "__main__":
    main()
