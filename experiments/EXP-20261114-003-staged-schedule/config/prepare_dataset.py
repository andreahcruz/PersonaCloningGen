"""Write the reordered execution file. Does not edit the control file."""
import hashlib
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
sys.path.insert(0, str(R / "config"))
sys.path.insert(0, str(REPO))

import schedule


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    control_path = REPO / schedule.CONTROL
    if sha(control_path) != schedule.CONTROL_SHA:
        raise SystemExit("control execution file hash changed")
    rows = schedule.read_jsonl(control_path)
    ordered, steps = schedule.order_rows(rows)
    dataset = R / "config/execution_dataset.jsonl"
    dataset.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8")
    dataset_sha = sha(dataset)
    meta = {"record_type": "meta", "dataset_sha256": dataset_sha, "n_rows": len(ordered), "control_sha256": schedule.CONTROL_SHA}
    assignments = [meta]
    for index, row in enumerate(ordered):
        assignments.append({"row_index": index, "split": row["split"], "group_id": row["group_id"], "id": row["id"]})
    (R / "config/execution_splits.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in assignments), encoding="utf-8")
    (R / "config/step_schedule.jsonl").write_text("".join(json.dumps(step, ensure_ascii=False) + "\n" for step in steps), encoding="utf-8")
    print(json.dumps({
        "dataset_sha256": dataset_sha,
        "rows": len(ordered),
        "steps": len(steps),
        "stage1_tokens": sum(step["supervised_tokens"] for step in steps if step["step"] <= 80),
        "total_tokens": sum(step["supervised_tokens"] for step in steps),
    }), flush=True)


if __name__ == "__main__":
    main()
