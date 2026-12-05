"""Report checkpoint files and host RAM. Does not train."""
import ctypes
import json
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


status = Status()
status.dwLength = ctypes.sizeof(Status)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
report = {"available_ram_bytes": int(status.ullAvailPhys)}
for name in ("checkpoint-25", "checkpoint-33"):
    folder = EXP / "adapter" / name
    report[name] = sorted(path.name for path in folder.iterdir()) if folder.is_dir() else None
data = json.loads((EXP / "metrics" / "training.json").read_text(encoding="utf-8"))
logged = [(entry["step"], entry["available_ram_bytes"]) for entry in data["logs"] if entry.get("loss") is not None]
report["ram_steps"] = {"first": logged[0], "tenth": logged[9], "last": logged[-1], "n": len(logged)}
state = json.loads((EXP / "adapter" / "checkpoint-33" / "trainer_state.json").read_text(encoding="utf-8"))
report["checkpoint_33_step"] = state.get("global_step")
report["checkpoint_33_max_steps"] = state.get("max_steps")
print(json.dumps(report, indent=2))
