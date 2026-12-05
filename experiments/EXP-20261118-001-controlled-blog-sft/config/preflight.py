"""Record GPU, host RAM, and disk before the one training trajectory."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]


def ram() -> int:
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


def main() -> None:
    free, total = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(EXP)
    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "dedicated_free_bytes": int(free),
        "dedicated_total_bytes": int(total),
        "host_ram_available_bytes": ram(),
        "disk_free_bytes": disk.free,
        "gpu_free_ok": int(free) >= 8 * 1024 ** 3,
        "ram_ok": ram() >= 6 * 1024 ** 3,
        "disk_ok": disk.free >= 4 * 1024 ** 3,
        "disk_requirement": "4 GiB covers five adapter snapshots and two optimizer checkpoints",
    }
    report["passed"] = report["gpu_free_ok"] and report["ram_ok"] and report["disk_ok"]
    (EXP / "metrics/preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
