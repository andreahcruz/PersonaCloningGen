"""Freeze a development suite that is family-disjoint from the 4,000 training visits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
TRAIN = EXP / "FROZEN_EXECUTION_TRAIN.jsonl"
BLOGS = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
WANTED = {f"validation_dear_saastr_{index:02d}" for index in range(1, 17, 2)} | {
    f"validation_conventional_{index:02d}" for index in range(17, 33, 2)
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    train_families = {row["group_id"] for row in read_jsonl(TRAIN)}
    train_ids = {row["source_document_id"] for row in read_jsonl(TRAIN)}
    prompts = []
    for row in read_jsonl(BLOGS):
        if row["prompt_id"] not in WANTED:
            continue
        if row["group_id"] in train_families or row["id"] in train_ids:
            raise RuntimeError(f"blog prompt overlaps training: {row['id']}")
        prompts.append({
            "prompt_id": row["prompt_id"],
            "medium": "blog",
            "source_id": row["id"],
            "group_id": row["group_id"],
            "stratum": row["stratum"],
            "title": row["title"],
            "instruction": row["instruction"],
            "max_new_tokens": 2008,
        })
    extra = {"linkedin": [], "x": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") not in extra or row.get("split") not in {"validation", "test"} or row.get("disposition") != "admitted":
            continue
        if not row.get("group_id") or row["group_id"] in train_families or row["id"] in train_ids:
            continue
        if row.get("authorship") not in {"ordinary_source_record", "confirmed_target_author"}:
            continue
        extra[row["source"]].append(row)
    for source, limit, budget in (("linkedin", 16, 551), ("x", 16, 160)):
        pool = sorted(extra[source], key=lambda item: (0 if item.get("split") == "validation" else 1, hashlib.sha256(f"seed-repro-v1|{item['id']}".encode()).hexdigest()))
        chosen = []
        used = set()
        for row in pool:
            if row["group_id"] in used:
                continue
            chosen.append(row)
            used.add(row["group_id"])
            if len(chosen) == limit:
                break
        if len(chosen) != limit:
            raise RuntimeError(f"{source} pool produced {len(chosen)}")
        for index, row in enumerate(chosen):
            prompts.append({
                "prompt_id": f"{source}_{index + 1:02d}",
                "medium": source,
                "source_id": row["id"],
                "group_id": row["group_id"],
                "stratum": source,
                "title": row.get("topic") or "",
                "instruction": row["instruction"],
                "max_new_tokens": budget,
                "topic_note": "The executed social topic is generic. The source body is not in the prompt. It is used only for copying checks.",
            })
    if len({row["group_id"] for row in prompts}) != len(prompts):
        raise RuntimeError("evaluation families are not disjoint")
    with (EXP / "FROZEN_EVAL_PROMPTS.jsonl").open("w", encoding="utf-8") as handle:
        for index, row in enumerate(prompts):
            row["seed"] = 9400 + index * 17
            row["temperature"] = 0.7
            row["top_p"] = 0.9
            row["repetition_penalty"] = 1.15
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"prompts": len(prompts), "by_medium": {name: sum(row["medium"] == name for row in prompts) for name in ("blog", "linkedin", "x")}}, indent=2))


if __name__ == "__main__":
    main()
