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
print(round(status.ullAvailPhys / 2**30, 2), "free_gb", round(status.ullTotalPhys / 2**30, 2), "total", "load", status.dwMemoryLoad)
