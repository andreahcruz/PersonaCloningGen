"""Replace 89 auxiliary EchoSign/Adobe Sign visits. Complete articles stay exact."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
CONTROL_SPLITS = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_splits.jsonl"
PLAN = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
ADMITTED = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
POOL = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_task_pool.jsonl"
PLAN_SHA = "0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17"
CONTROL_SHA = "ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922"
CLUSTER = re.compile(r"echosign|adobe sign", re.I)
EXPECTED = {"opening": 49, "continuation": 33, "x": 4, "linkedin": 3}


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def task_key(row):
    if row.get("task") == "complete_short":
        return row["source"]
    return row["task"]


def shares(rows):
    total = sum(int(row.get("supervised_tokens") or 0) for row in rows)
    by_task = Counter()
    for row in rows:
        by_task[task_key(row)] += int(row.get("supervised_tokens") or 0)
    return {
        "supervised_tokens": total,
        "task_counts": dict(Counter(task_key(row) for row in rows)),
        "task_token_share": {name: by_task[name] / total for name in sorted(by_task)},
        "source_families": len({row["group_id"] for row in rows}),
        "families_by_task": {
            name: len({row["group_id"] for row in rows if task_key(row) == name})
            for name in sorted({task_key(row) for row in rows})
        },
    }


def select(pool, needed, blocked_groups, blocked_docs, same_task_docs, any_task_docs, eval_groups, same_task_groups, already_chosen):
    fresh = []
    reused_other_task = []
    for row in pool:
        doc = row["source_document_id"]
        group = row["group_id"]
        if doc in blocked_docs or doc in already_chosen or group in blocked_groups or group in eval_groups or group in same_task_groups:
            continue
        if doc in same_task_docs:
            continue
        if doc in any_task_docs:
            reused_other_task.append(row)
        else:
            fresh.append(row)
    fresh.sort(key=lambda row: row["id"])
    reused_other_task.sort(key=lambda row: row["id"])
    chosen = fresh[:needed]
    tier = "unused_source_document"
    if len(chosen) < needed:
        chosen = chosen + reused_other_task[: needed - len(chosen)]
        tier = "mixed_unused_then_other_task"
    return chosen, {
        "needed": needed,
        "fresh_available": len(fresh),
        "other_task_available": len(reused_other_task),
        "selected": len(chosen),
        "from_unused_documents": min(len(fresh), needed),
        "from_documents_already_in_another_task": max(0, len(chosen) - min(len(fresh), needed)),
        "tier": tier if len(chosen) == needed else "shortfall",
    }


def main():
    assert file_sha(PLAN) == PLAN_SHA
    assert file_sha(CONTROL) == CONTROL_SHA
    control = read_jsonl(CONTROL)
    plan = read_jsonl(PLAN)
    admitted = read_jsonl(ADMITTED)
    pool = read_jsonl(POOL)
    assert len(control) == 4016 and len(plan) == 4000
    assert [row["id"] for row in control[:4000]] == [row["row_id"] for row in plan]
    by_doc = {row["id"]: row for row in admitted}
    eval_groups = {row["group_id"] for row in admitted if row.get("split") in {"validation", "test"}}
    cluster_docs = {row["id"] for row in admitted if CLUSTER.search(row.get("body") or "")}
    cluster_groups = {by_doc[doc]["group_id"] for doc in cluster_docs if doc in by_doc}

    targets = []
    for index, row in enumerate(control[:4000]):
        doc = row.get("source_document_id")
        if doc in cluster_docs:
            targets.append(index)
    found = Counter(task_key(control[index]) for index in targets)
    if dict(found) != {"complete_article": 82, "opening": 49, "continuation": 33, "x": 4, "linkedin": 3}:
        report = {"status": "shortfall", "reason": "cluster visit counts differ from the approved 82/49/33/4/3", "found": dict(found)}
        (R / "metrics").mkdir(parents=True, exist_ok=True)
        (R / "metrics/dataset_diff.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(report["reason"])

    replace_indexes = [index for index in targets if task_key(control[index]) != "complete_article"]
    assert Counter(task_key(control[index]) for index in replace_indexes) == Counter(EXPECTED)

    pool_by_task = {}
    for row in pool:
        if row.get("split") != "train":
            continue
        pool_by_task.setdefault(task_key(row), []).append(row)

    kept_docs_by_task = {}
    kept_groups_by_task = {}
    any_kept = set()
    for index, row in enumerate(control[:4000]):
        if index in set(replace_indexes):
            continue
        kept_docs_by_task.setdefault(task_key(row), set()).add(row["source_document_id"])
        kept_groups_by_task.setdefault(task_key(row), set()).add(row["group_id"])
        any_kept.add(row["source_document_id"])

    chosen = {}
    availability = {}
    already_chosen = set()
    for name, count in EXPECTED.items():
        picks, info = select(
            pool_by_task.get(name, []),
            count,
            cluster_groups,
            cluster_docs,
            kept_docs_by_task.get(name, set()),
            any_kept,
            eval_groups,
            kept_groups_by_task.get(name, set()),
            already_chosen,
        )
        already_chosen.update(row["source_document_id"] for row in picks)
        availability[name] = info
        if len(picks) != count:
            report = {"status": "shortfall", "availability": availability}
            (R / "metrics").mkdir(parents=True, exist_ok=True)
            (R / "metrics/dataset_diff.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(f"shortfall for {name}: {info}")
        chosen[name] = picks

    import sys
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config"))
    from transformers import AutoTokenizer
    from pilot_contract import canonical

    tokenizer = AutoTokenizer.from_pretrained(REPO / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)
    cursors = {name: 0 for name in EXPECTED}
    rewritten = []
    manifest = []
    for index, row in enumerate(control):
        if index not in set(replace_indexes):
            rewritten.append(row)
            continue
        name = task_key(row)
        replacement = dict(chosen[name][cursors[name]])
        cursors[name] += 1
        packed = canonical(tokenizer, replacement)
        assert packed["supervised"] == replacement["supervised_tokens"]
        assert replacement["output"]
        assert replacement["task"] == row["task"] and task_key(replacement) == name
        rewritten.append(replacement)
        manifest.append({
            "index": index,
            "task": name,
            "removed_id": row["id"],
            "removed_source_document_id": row["source_document_id"],
            "removed_group_id": row["group_id"],
            "removed_supervised_tokens": row["supervised_tokens"],
            "replacement_id": replacement["id"],
            "replacement_source_document_id": replacement["source_document_id"],
            "replacement_group_id": replacement["group_id"],
            "replacement_supervised_tokens": replacement["supervised_tokens"],
            "replacement_output_sha256": hashlib.sha256(replacement["output"].encode("utf-8")).hexdigest(),
            "already_a_complete_article_visit": replacement["source_document_id"] in kept_docs_by_task.get("complete_article", set()),
        })

    before = shares(control[:4000])
    after = shares(rewritten[:4000])
    introduced = sum(1 for row in manifest if not row["already_a_complete_article_visit"])
    already_article = sum(1 for row in manifest if row["already_a_complete_article_visit"])
    report = {
        "status": "ready",
        "plan_sha256": PLAN_SHA,
        "control_sha256": CONTROL_SHA,
        "replaced": dict(EXPECTED),
        "complete_articles_unchanged": 1600,
        "unchanged_training_rows": 4000 - 89,
        "validation_rows_unchanged": 16,
        "availability": availability,
        "before": before,
        "after": after,
        "token_delta": after["supervised_tokens"] - before["supervised_tokens"],
        "confounding": {
            "replacement_visits": 89,
            "replacements_whose_source_was_not_already_a_complete_article": introduced,
            "replacements_whose_source_was_already_a_complete_article": already_article,
            "note": "New auxiliary documents change which short texts the model sees. Complete-article visits are the same 1,600 rows.",
        },
    }
    write_jsonl(R / "config/execution_dataset.jsonl", rewritten)
    dataset_sha = file_sha(R / "config/execution_dataset.jsonl")
    old_splits = read_jsonl(CONTROL_SPLITS)
    new_splits = [{"record_type": "meta", "dataset_sha256": dataset_sha, "n_rows": 4016}]
    for index, row in enumerate(rewritten):
        new_splits.append({"row_index": index, "split": "train" if index < 4000 else "validation", "group_id": row["group_id"]})
    assert [row["split"] for row in old_splits[1:]] == [row["split"] for row in new_splits[1:]]
    write_jsonl(R / "config/execution_splits.jsonl", new_splits)
    write_jsonl(R / "config/replacement_manifest.jsonl", manifest)
    report["dataset_sha256"] = dataset_sha
    report["split_manifest_sha256"] = file_sha(R / "config/execution_splits.jsonl")
    (R / "metrics").mkdir(parents=True, exist_ok=True)
    (R / "metrics/dataset_diff.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
