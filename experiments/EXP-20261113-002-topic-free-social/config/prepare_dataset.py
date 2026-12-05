"""Rewrite only X and LinkedIn instructions. Outputs and blog rows stay exact."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
CONTROL = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
CONTROL_SPLITS = REPO / "experiments/EXP-20261111-010-multitask-training/config/execution_splits.jsonl"
PLAN = REPO / "experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl"
PLAN_SHA = "0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17"
X_OLD = "Write an X post in the style of Jason Lemkin about: a sharp SaaS observation"
X_NEW = "Write an X post in the style of Jason Lemkin."
LINKEDIN_OLD = "Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway"
LINKEDIN_NEW = "Write a LinkedIn post in the style of Jason Lemkin."


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rewrite_row(row, index):
    """Training rows 0-3999 only. Validation rows are returned unchanged."""
    if index >= 4000:
        return dict(row)
    source = row.get("source")
    task = row.get("task")
    if task == "complete_short" and source == "x":
        if row.get("instruction") != X_OLD:
            raise AssertionError(("unexpected X instruction", row.get("id"), row.get("instruction")))
        updated = dict(row)
        updated["instruction"] = X_NEW
        return updated
    if task == "complete_short" and source == "linkedin":
        if row.get("instruction") != LINKEDIN_OLD:
            raise AssertionError(("unexpected LinkedIn instruction", row.get("id"), row.get("instruction")))
        updated = dict(row)
        updated["instruction"] = LINKEDIN_NEW
        return updated
    return dict(row)


def diff_report(control, rewritten):
    if len(control) != len(rewritten):
        raise AssertionError("row count changed")
    counts = {"x": 0, "linkedin": 0, "unchanged": 0}
    for index, (old, new) in enumerate(zip(control, rewritten)):
        if old.get("output") != new.get("output"):
            raise AssertionError(("output changed", index, old.get("id")))
        if old.get("id") != new.get("id") or old.get("source") != new.get("source") or old.get("task") != new.get("task"):
            raise AssertionError(("identity changed", index))
        instruction_changed = old.get("instruction") != new.get("instruction")
        other = {key: value for key, value in old.items() if key != "instruction"}
        other_new = {key: value for key, value in new.items() if key != "instruction"}
        if other != other_new:
            raise AssertionError(("field other than instruction changed", index, old.get("id")))
        if not instruction_changed:
            counts["unchanged"] += 1
            continue
        if index >= 4000 or new.get("task") != "complete_short" or new.get("source") not in {"x", "linkedin"}:
            raise AssertionError(("instruction changed outside social training rows", index))
        if new["source"] == "x" and new["instruction"] != X_NEW:
            raise AssertionError("X rewrite mismatch")
        if new["source"] == "linkedin" and new["instruction"] != LINKEDIN_NEW:
            raise AssertionError("LinkedIn rewrite mismatch")
        counts[new["source"]] += 1
    if counts != {"x": 700, "linkedin": 300, "unchanged": 3016}:
        raise AssertionError(counts)
    return counts


def main():
    if file_sha(PLAN) != PLAN_SHA:
        raise SystemExit("exposure plan hash changed")
    control = read_jsonl(CONTROL)
    plan = read_jsonl(PLAN)
    if [row["id"] for row in control[:4000]] != [row["row_id"] for row in plan]:
        raise SystemExit("training row order does not match the frozen plan")
    rewritten = [rewrite_row(row, index) for index, row in enumerate(control)]
    counts = diff_report(control, rewritten)
    destination = R / "config/execution_dataset.jsonl"
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rewritten:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    dataset_sha = file_sha(destination)
    splits = read_jsonl(CONTROL_SPLITS)
    if splits[0].get("n_rows") != 4016 or len(splits) != 4017:
        raise SystemExit("control split manifest shape changed")
    splits[0]["dataset_sha256"] = dataset_sha
    split_path = R / "config/execution_splits.jsonl"
    with split_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in splits:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    token_delta = measure_tokens(control, rewritten)
    report = {
        "control_dataset_sha256": file_sha(CONTROL),
        "dataset_sha256": dataset_sha,
        "split_manifest_sha256": file_sha(split_path),
        "plan_sha256": PLAN_SHA,
        "counts": counts,
        "instructions": {"x": X_NEW, "linkedin": LINKEDIN_NEW},
        "token_delta": token_delta,
    }
    (R / "metrics").mkdir(parents=True, exist_ok=True)
    (R / "metrics/dataset_diff.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def measure_tokens(control, rewritten):
    import sys
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config"))
    from transformers import AutoTokenizer
    from pilot_contract import canonical
    tokenizer = AutoTokenizer.from_pretrained(REPO / "host_finetune/output/lemkin_lora_relabel", local_files_only=True)
    summary = {
        "x": {"n": 0, "sequence_before": 0, "sequence_after": 0, "supervised_before": 0, "supervised_after": 0, "supervised_rows_changed": 0},
        "linkedin": {"n": 0, "sequence_before": 0, "sequence_after": 0, "supervised_before": 0, "supervised_after": 0, "supervised_rows_changed": 0},
    }
    long_blog = {"n": 0, "outputs_identical": 0, "endings_identical": 0}
    for index, (old, new) in enumerate(zip(control, rewritten)):
        if new.get("source") == "blog" and len(new.get("output") or "") > 2000:
            long_blog["n"] += 1
            long_blog["outputs_identical"] += int(old["output"] == new["output"])
            long_blog["endings_identical"] += int(old["output"][-80:] == new["output"][-80:])
        if index >= 4000 or new.get("task") != "complete_short":
            continue
        before = canonical(tokenizer, old)
        after = canonical(tokenizer, new)
        bucket = summary[new["source"]]
        bucket["n"] += 1
        bucket["sequence_before"] += len(before["input_ids"])
        bucket["sequence_after"] += len(after["input_ids"])
        bucket["supervised_before"] += before["supervised"]
        bucket["supervised_after"] += after["supervised"]
        bucket["supervised_rows_changed"] += int(before["supervised"] != after["supervised"])
        if tokenizer.decode(after["input_ids"][after["start"]:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False) != new["output"].strip():
            raise AssertionError(("assistant target changed", new["id"]))
    for bucket in summary.values():
        bucket["sequence_delta"] = bucket["sequence_after"] - bucket["sequence_before"]
        bucket["supervised_delta"] = bucket["supervised_after"] - bucket["supervised_before"]
    summary["long_blog_outputs"] = long_blog
    return summary


if __name__ == "__main__":
    main()
