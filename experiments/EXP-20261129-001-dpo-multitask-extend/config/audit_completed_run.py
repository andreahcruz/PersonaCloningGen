"""Recover pass-2 evidence and the completed-run time breakdown. Does not train."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask"
EXPECTED_ADAPTER = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
EXPECTED_PAIRS = "57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def pairs_hash(path: Path) -> str:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
    return hashlib.sha256(payload.encode()).hexdigest(), len(rows)


def main() -> None:
    adapter = dir_hash(OLD / "raw/multitask/step_8000/adapter")
    digest, count = pairs_hash(OLD / "raw/pairs.jsonl")
    optimizer = OLD / "raw/multitask/step_8000/optimizer.pt"
    steps = [json.loads(line) for line in (OLD / "metrics/steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_task = defaultdict(list)
    for row in steps:
        by_task[row["task_key"]].append(row["step_seconds"])
    identity = json.loads((OLD / "metrics/identity.json").read_text(encoding="utf-8"))
    record = {
        "adapter_sha256": adapter,
        "adapter_matches": adapter == EXPECTED_ADAPTER,
        "pairs_sha256": digest,
        "pairs_match": digest == EXPECTED_PAIRS,
        "pairs": count,
        "optimizer_present": optimizer.exists(),
        "optimizer_bytes": optimizer.stat().st_size,
        "scheduler_in_checkpoint": False,
        "rng_state_saved": False,
        "steps": len(steps),
        "sum_step_seconds": round(sum(row["step_seconds"] for row in steps), 1),
        "elapsed_seconds": identity["elapsed_seconds"],
        "unallocated_seconds": round(identity["elapsed_seconds"] - sum(row["step_seconds"] for row in steps), 1),
        "mean_step_seconds_by_task": {key: round(sum(values) / len(values), 3) for key, values in by_task.items()},
        "checkpoint250_unchanged": identity["checkpoint250_unchanged"],
        "learning_rate": identity["learning_rate"],
    }
    out = Path(__file__).resolve().parents[1] / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "completed_run_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
