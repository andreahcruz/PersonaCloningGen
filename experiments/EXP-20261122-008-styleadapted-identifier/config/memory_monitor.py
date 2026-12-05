"""External memory log for the style-identifier training run."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "metrics" / "memory.jsonl"
DONE = EXP / "metrics" / "training.json"


def ram() -> dict:
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return {"available_gib": round(status.ullAvailPhys / 1024**3, 2)}


def main() -> None:
    while True:
        shared = None
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=20,
            ).strip().split(",")
            used, util = int(raw[0]), int(raw[1])
        except Exception:
            used, util = None, None
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **ram(), "nvidia_used_mib": used, "utilization_pct": util, "shared_note": shared}
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if DONE.is_file():
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
