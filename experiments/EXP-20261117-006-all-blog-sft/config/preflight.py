"""Record host resources before the long-document probe. Does not train."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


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


def main() -> None:
    status = Status()
    status.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    disk = shutil.disk_usage(EXP)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()
    text = f"""# Resource preflight

GPU: {gpu}.
The training gate requires 8 GiB of dedicated free memory before the model load. Windows shared GPU memory is not counted.

Host RAM available: {status.ullAvailPhys} bytes.
The launch refuses to start below 6 GiB. Training stops if available RAM stays under 1 GiB for three optimizer-step readings.
Cache is released at an optimizer step when dedicated free memory is under 1 GiB, or when free memory is under 2 GiB and at least 1 GiB is reserved-but-unallocated, or when host RAM is under 4 GiB and at least 1 GiB is reserved-but-unallocated.

Disk free on this volume: {disk.free} bytes.
Checkpoints keep the two newest optimizer states. A host-RAM stop resumes from that state.

A one-step probe on the longest frozen article runs before the 319-step schedule. The probe writes `metrics/long_probe.json` and does not write the training adapter.
"""
    (EXP / "RESOURCE_PREFLIGHT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
