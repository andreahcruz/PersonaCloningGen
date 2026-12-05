"""Rerun the same frozen schedule after a host-RAM stop.

Each launch resumes the newest checkpoint. A launch that does not advance
the step count ends the loop.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PY = ROOT / "host_finetune" / ".venv" / "Scripts" / "python.exe"
TRAIN = EXP / "config" / "train.py"
REPORT = EXP / "metrics" / "training.json"
REQUIRED = ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"]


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
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"{folder.name} is missing {missing}")
    state = json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state["global_step"])


def main() -> None:
    seen = latest_step()
    for attempt in range(1, 41):
        if REPORT.is_file():
            prior = json.loads(REPORT.read_text(encoding="utf-8"))
            step = prior.get("optimizer_steps") or seen
            archive = EXP / "metrics" / f"training_stopped_step{step}.json"
            if not archive.is_file():
                shutil.copyfile(REPORT, archive)
        free = available_ram()
        print(f"attempt {attempt} resume_from {seen} ram {free}", flush=True)
        if free < 6 * 1024 ** 3:
            print("STOP host RAM stayed under 6 GiB", flush=True)
            return
        started = time.time()
        result = subprocess.run([str(PY), "-B", str(TRAIN)], cwd=ROOT)
        report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.is_file() else {}
        step = int(report.get("optimizer_steps") or 0)
        print(
            f"attempt {attempt} status {report.get('status')} step {step} "
            f"reason {report.get('stop_reason')} exit {result.returncode} "
            f"seconds {round(time.time() - started, 1)}",
            flush=True,
        )
        expected = json.loads((EXP / "config" / "schedule.json").read_text(encoding="utf-8"))["optimizer_steps"]
        if report.get("status") == "PASS" and step == expected:
            return
        if step <= seen:
            print("STOP step did not advance", flush=True)
            return
        if report.get("status") != "STOPPED":
            print("STOP unexpected status", flush=True)
            return
        seen = step


if __name__ == "__main__":
    main()
