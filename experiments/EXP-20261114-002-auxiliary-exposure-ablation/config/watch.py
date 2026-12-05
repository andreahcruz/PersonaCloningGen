"""Read-only monitor for an already running worker. Does not launch training."""
import importlib.util
import json
import sys
import time
from pathlib import Path
import psutil

R = Path(__file__).resolve().parents[1]
REPO = R.parents[1]
SEG = REPO / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config/resources.py"
PID = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("segment_resources", SEG)
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


def read_json(path):
    for _ in range(5):
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
            if text:
                return json.loads(text)
        except (json.JSONDecodeError, OSError):
            pass
        time.sleep(0.2)
    return {}


def main():
    pressure = resources.Pressure()
    while psutil.pid_exists(PID):
        sample = resources.resources(PID)
        progress = read_json(R / "metrics/progress.json")
        last = progress.get("last") or {}
        print(
            f"step {progress.get('global_step', 0)}/250 loss {last.get('loss')} lr {last.get('learning_rate')} "
            f"supervised {last.get('supervised_tokens')} throughput {None if last.get('tokens_per_second') is None else round(last['tokens_per_second'], 1)} tok/s "
            f"gpu {sample['gpu_util_pct']:.0f}% {sample['gpu_used_mib']:.0f}/{sample['gpu_total_mib']:.0f} MiB "
            f"ram {sample['ram_available_bytes']/1024**3:.2f} GiB checkpoints {progress.get('checkpoints')} worker running",
            flush=True,
        )
        _warnings, reason = pressure.update(sample, time.monotonic())
        if reason:
            print(f"policy_stop {reason}", flush=True)
            parent = psutil.Process(PID)
            children = parent.children(recursive=True)
            for child in reversed(children):
                child.terminate()
            parent.terminate()
            return
        time.sleep(5)
    print("worker_exited", flush=True)


if __name__ == "__main__":
    main()
