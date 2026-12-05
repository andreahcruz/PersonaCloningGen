import ctypes
import shutil
from pathlib import Path

import torch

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
free, total = torch.cuda.mem_get_info()
disk = shutil.disk_usage(Path(__file__).resolve().parents[1])
print({
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_free": int(free),
    "gpu_total": int(total),
    "host_ram_available": int(status.ullAvailPhys),
    "disk_free": int(disk.free),
})
