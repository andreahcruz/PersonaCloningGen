"""Build the reviewed Design A execution file before any training step.

The six omitted X posts are the shortest admitted training X rows in the
checkpoint-250 execution file, ties broken by source id. That rule was fixed
in EXP-20261114-005 and is rechecked here before any adapter is trained.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP = Path(__file__).resolve().parents[1]
EXEC010 = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
POOL = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_task_pool.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
TOKENIZER = ROOT / "host_finetune/output/lemkin_lora_relabel"
ADAPTER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/adapter_model.safetensors"
EXPECTED_ADAPTER = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_TOKENS = 2190077
EXPECTED_DROPPED = ["x:14086", "x:17166", "x:12367", "x:16142", "x:18240", "x:19810"]
SEED = 42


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
    assert sha256_file(ADAPTER) == EXPECTED_ADAPTER, "checkpoint 250 hash changed"
    train = []
    validation = []
    for row in read_jsonl(EXEC010):
        (validation if row.get("split") == "validation" else train).append(row)
    assert len(train) == 4000 and len(validation) == 16

    complete = [row for row in train if row["task"] == "complete_article"]
    social = [row for row in train if row["task"] == "complete_short"]
    assert len(complete) == 1600
    x_rows = [row for row in social if row["source"] == "x"]
    linkedin_rows = [row for row in social if row["source"] == "linkedin"]
    assert len(x_rows) == 700 and len(linkedin_rows) == 300

    by_source = defaultdict(list)
    for row in train:
        by_source[row["source_document_id"]].append(row)
    auxiliary_only = []
    for source_id, rows in by_source.items():
        tasks = {row["task"] for row in rows}
        if "complete_article" not in tasks and tasks & {"opening", "continuation"}:
            auxiliary_only.append(source_id)
    pool = {}
    for row in read_jsonl(POOL):
        if row.get("task") == "complete_article" and row.get("split") == "train":
            pool.setdefault(row["source_document_id"], row)
    restored = [pool[source_id] for source_id in sorted(auxiliary_only)]
    assert len(restored) == 30

    dropped = sorted(x_rows, key=lambda row: (row["supervised_tokens"], row["source_document_id"]))[:6]
    dropped_ids = [row["source_document_id"] for row in dropped]
    assert dropped_ids == EXPECTED_DROPPED, dropped_ids
    kept_x = [row for row in x_rows if row["source_document_id"] not in set(dropped_ids)]
    assert len(kept_x) == 694

    articles = complete + restored
    visits = articles + kept_x + linkedin_rows
    assert len(visits) == 2624
    assert len({row["source_document_id"] for row in visits}) == 2624
    tokens = sum(row["supervised_tokens"] for row in visits)
    assert tokens == EXPECTED_TOKENS, tokens

    admitted = {}
    families = defaultdict(set)
    for row in read_jsonl(ADMITTED):
        admitted[row["id"]] = row
        families[row["group_id"]].add(row["split"])
    family_leaks = []
    for row in visits:
        owner = admitted[row["source_document_id"]]
        assert owner["split"] == "train", row["source_document_id"]
        assert owner["group_id"] == row["group_id"]
        other = families[row["group_id"]] - {"train"}
        if other:
            family_leaks.append({"source_document_id": row["source_document_id"], "splits": sorted(families[row["group_id"]])})
    for row in visits:
        body = admitted[row["source_document_id"]]["body"].strip()
        assert row["output"].strip() == body, row["source_document_id"]
        assert row["task"] in {"complete_article", "complete_short"}

    order = visits[:]
    random.Random(SEED).shuffle(order)
    rows = order + validation
    val_ids = {row["source_document_id"] for row in validation}
    overlap = sorted(val_ids & {row["source_document_id"] for row in order})
    assert not overlap, overlap

    sys.path.insert(0, str(ROOT / "experiments/EXP-20261111-010-multitask-training/config"))
    from transformers import AutoTokenizer
    from pilot_contract import canonical
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    tokenizer.model_max_length = 10**9
    checked = []
    for row in rows:
        result = canonical(tokenizer, row, capacity=16384)
        assert result["supervised"] == row["supervised_tokens"], (row["source_document_id"], result["supervised"], row["supervised_tokens"])
        assert result["labels"][-1] == tokenizer.convert_tokens_to_ids("<|eot_id|>")
        checked.append(result["supervised"])
    assert sum(checked[:2624]) == EXPECTED_TOKENS

    out = EXP / "config/execution_dataset.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    dataset_sha = sha256_file(out)
    assignments = []
    for index, row in enumerate(rows):
        assignments.append({
            "row_index": index,
            "split": "validation" if index >= 2624 else "train",
            "group_id": row["group_id"],
            "source_document_id": row["source_document_id"],
        })
    from host_finetune.split_groups import write_assignment_file

    manifest = EXP / "config/execution_splits.jsonl"
    write_assignment_file(manifest, dataset_sha, assignments)
    # The helper writes its own header hash only if we pass the digest. Re-read and confirm.
    from host_finetune.split_groups import assert_manifest_matches

    assert_manifest_matches(manifest, out)

    windows = []
    for start in range(0, 2624, 16):
        window = order[start:start + 16]
        windows.append({
            "step": start // 16 + 1,
            "supervised_tokens": sum(row["supervised_tokens"] for row in window),
            "formats": dict(Counter(row["source"] for row in window)),
            "source_document_ids": [row["source_document_id"] for row in window],
        })
    assert len(windows) == 164 and sum(item["supervised_tokens"] for item in windows) == EXPECTED_TOKENS
    (EXP / "config/step_schedule.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in windows),
        encoding="utf-8",
    )
    report = {
        "status": "PASS",
        "visits": 2624,
        "optimizer_steps": 164,
        "supervised_tokens": EXPECTED_TOKENS,
        "unique_source_documents": 2624,
        "blog": 1630,
        "x": 694,
        "linkedin": 300,
        "openings": 0,
        "continuations": 0,
        "repeated_source_documents": 0,
        "omitted_x": [
            {
                "source_document_id": row["source_document_id"],
                "group_id": row["group_id"],
                "supervised_tokens": row["supervised_tokens"],
                "reason": "shortest six X rows in the checkpoint-250 train file, ties by source id, fixed in EXP-20261114-005 before this run",
            }
            for row in dropped
        ],
        "visit_order": "seed 42 shuffle of the reviewed document set, written before training",
        "validation_rows": 16,
        "validation_source_overlap": overlap,
        "train_rows_whose_group_also_has_nontrain_admitted_docs": len(family_leaks),
        "context_capacity": 16384,
        "context_exceptions": 0,
        "targets_truncated": 0,
        "end_of_turn_checked": len(rows),
        "dataset_sha256": dataset_sha,
        "checkpoint_250_sha256": EXPECTED_ADAPTER,
        "tokenizer": str(TOKENIZER),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/preflight_dataset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "visits", "supervised_tokens", "dataset_sha256", "train_rows_whose_group_also_has_nontrain_admitted_docs")}, indent=2))


if __name__ == "__main__":
    main()
