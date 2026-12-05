"""Record RAM, VRAM, and disk before the mixed-format load."""
from __future__ import annotations

import ctypes
import json
import shutil
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def ram() -> tuple[int, int]:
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
    return int(status.ullAvailPhys), int(status.ullTotalPhys)


def main() -> None:
    import torch

    free, total = ram()
    gpu_free, gpu_total = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(EXP)
    report = {
        "available_ram_bytes": free,
        "total_ram_bytes": total,
        "gpu_free_bytes": int(gpu_free),
        "gpu_total_bytes": int(gpu_total),
        "disk_free_bytes": disk.free,
        "safe": free >= 8 * 1024 ** 3 and gpu_free >= 8 * 1024 ** 3 and disk.free >= 4 * 1024 ** 3,
    }
    (EXP / "metrics" / "resource_preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["safe"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
