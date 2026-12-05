"""Train to each predeclared milestone, then score the frozen screen.

The cosine horizon stays at 644 steps on every resume. A milestone stop
does not change the learning-rate schedule.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PY = ROOT / "host_finetune" / ".venv" / "Scripts" / "python.exe"
TRAIN = EXP / "config" / "train.py"
EVAL = EXP / "config" / "milestone_eval.py"
SCORE = EXP / "config" / "score_screen.py"
REPORT = EXP / "metrics" / "training.json"


def available_ram() -> int:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPhys)


def latest_step() -> int:
    folders = list((EXP / "adapter").glob("checkpoint-*"))
    if not folders:
        return 0
    folder = max(folders, key=lambda path: int(path.name.rsplit("-", 1)[1]))
    state = json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state["global_step"])


def launch(milestone: int) -> dict:
    if REPORT.is_file():
        prior = json.loads(REPORT.read_text(encoding="utf-8"))
        archive = EXP / "metrics" / f"training_stopped_step{prior.get('optimizer_steps')}.json"
        if not archive.is_file():
            shutil.copyfile(REPORT, archive)
    env = os.environ.copy()
    env.pop("BLOG_PROBE", None)
    env["TRAIN_UNTIL"] = str(milestone)
    subprocess.run([str(PY), "-B", str(TRAIN)], cwd=ROOT, env=env, check=False)
    return json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.is_file() else {}


def seed_baselines() -> None:
    """Reuse identical one-epoch generations for the eight screen prompts."""
    previous = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
    wanted = {json.loads(line)["prompt_id"] for line in (EXP / "FROZEN_SCREEN_SAMPLE.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    out = EXP / "raw" / "screen_generations.jsonl"
    if out.is_file():
        return
    with out.open("w", encoding="utf-8") as handle:
        for line in previous.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["prompt_id"] not in wanted or row["arm"] not in {"checkpoint_250", "step-215"}:
                continue
            if row["arm"] == "step-215":
                row["arm"] = "one-epoch-215"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    seed_baselines()
    schedule = json.loads((EXP / "config" / "schedule.json").read_text(encoding="utf-8"))
    milestones = schedule["generation_steps"]
    scored: list[dict] = []
    for milestone in milestones:
        while latest_step() < milestone:
            free = available_ram()
            print(f"train toward {milestone} from {latest_step()} ram {free}", flush=True)
            if free < 6 * 1024 ** 3:
                print("STOP host RAM stayed under 6 GiB", flush=True)
                return
            seen = latest_step()
            started = time.time()
            report = launch(milestone)
            step = int(report.get("optimizer_steps") or 0)
            print(
                f"status {report.get('status')} step {step} reason {report.get('stop_reason')} "
                f"seconds {round(time.time() - started, 1)}",
                flush=True,
            )
            if report.get("status") == "FAIL" or step <= seen:
                print("STOP training did not advance", flush=True)
                return
            if step < milestone and report.get("stop_reason") not in {"ram_floor", "dedicated_headroom"}:
                print("STOP unexpected short segment", flush=True)
                return
        print(f"evaluate step {milestone}", flush=True)
        result = subprocess.run([str(PY), "-B", str(EVAL), str(milestone)], cwd=ROOT)
        if result.returncode != 0:
            print("STOP milestone evaluation failed", flush=True)
            return
        scored_run = subprocess.run([sys.executable, "-B", str(SCORE)], cwd=ROOT)
        if scored_run.returncode != 0:
            print("STOP screen scoring failed", flush=True)
            return
        screen = json.loads((EXP / "metrics" / "screen_scores.json").read_text(encoding="utf-8"))
        scored.append(screen["latest"])
        if len(scored) >= 3:
            best = min(scored[:-2], key=lambda row: row["combined"])
            recent = scored[-2:]
            worse = all(
                row["style"] >= best["style"] + 0.05 and row["perspective"] >= best["perspective"] + 0.05
                for row in recent
            )
            if worse and recent[-1]["validation_loss"] > best["validation_loss"]:
                (EXP / "metrics" / "early_stop.json").write_text(json.dumps({
                    "stopped_after_step": milestone,
                    "best_screen_step": best["step"],
                    "reason": "two consecutive screen milestones were worse on style and perspective and validation loss rose",
                }, indent=2) + "\n", encoding="utf-8")
                print(f"EARLY STOP after {milestone}; best screen step {best['step']}", flush=True)
                return
    print("TRAJECTORY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
