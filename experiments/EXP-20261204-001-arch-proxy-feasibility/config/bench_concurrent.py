"""Compare one 1B worker with two independent workers on the same GPU.

Each worker is a separate process with its own adapter, optimizer, and seed.
The compared workload is one full 48-example context epoch per worker.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PY = ROOT / "host_finetune/.venv/Scripts/python.exe"
SCRIPT = EXP / "config/bench_train.py"


def launch(workers: int, batch: int) -> dict:
    logs = []
    processes = []
    started = time.perf_counter()
    for index in range(workers):
        path = EXP / "raw/logs" / f"concurrent-w{workers}-b{batch}-{index}.log"
        handle = path.open("w", encoding="utf-8")
        command = [
            str(PY), "-B", str(SCRIPT), "--worker",
            "--model", "1b", "--precision", "bf16",
            "--batch", str(batch), "--grad-checkpoint", "1", "--bucket", "1",
            "--accum", "1", "--seq-cap", "2048", "--workload", "context",
            "--save-adapter", "0",
        ]
        processes.append(subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True))
        logs.append((path, handle))
    codes = [process.wait() for process in processes]
    elapsed = time.perf_counter() - started
    for _path, handle in logs:
        handle.close()
    results = []
    for path, _handle in logs:
        text = path.read_text(encoding="utf-8", errors="replace")
        result = None
        for line in text.splitlines():
            if line.startswith("RESULT "):
                result = json.loads(line[len("RESULT "):])
        results.append(result or {"stable": False, "error": text[-500:]})
    supervised = sum((row.get("supervised_tokens_per_step") or 0) * (row.get("measured_steps") or 0) for row in results)
    return {
        "workers": workers,
        "batch": batch,
        "wall_seconds": round(elapsed, 3),
        "exit_codes": codes,
        "stable": all(row.get("stable") for row in results),
        "supervised_tokens": supervised,
        "aggregate_supervised_tokens_per_s": round(supervised / elapsed, 2) if elapsed else 0,
        "per_worker": [{
            "stable": row.get("stable"),
            "oom": row.get("oom"),
            "supervised_tokens_per_s": row.get("supervised_tokens_per_s"),
            "peak_allocated_mib": row.get("peak_allocated_mib"),
            "nvidia_used_max_mib": row.get("nvidia_used_max_mib"),
            "gpu_util_mean": row.get("gpu_util_mean"),
            "error": (row.get("error") or "")[:240],
        } for row in results],
    }


def main() -> None:
    reports = []
    if "--skip-batch2" in sys.argv:
        reports.append({
            "workers": 2,
            "batch": 2,
            "wall_seconds": 235,
            "stable": False,
            "aggregate_supervised_tokens_per_s": 0,
            "note": "Stopped by hand after 235 seconds. nvidia-smi stayed near 15775 MiB and 100 percent GPU. One worker finishes this same epoch in about 11 seconds of optimizer time plus about 8 seconds of loading. Two copies of the fastest 1B configuration do not produce a speedup.",
        })
    else:
        reports.append(launch(2, 2))
    if not reports[0]["stable"]:
        reports.append(launch(2, 1))
    if reports[-1]["stable"] and reports[-1]["workers"] == 2:
        single = None
        for line in (EXP / "metrics/train_bench.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("config_id") == "1b-bf16-b1-gc1-bucket1-accum1-cap2048-context" and row.get("stable"):
                single = row
                break
        if single and reports[-1]["aggregate_supervised_tokens_per_s"] > (single.get("supervised_tokens_per_s") or 0) * 1.15:
            reports.append(launch(4, 1))
    (EXP / "metrics/concurrent.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
