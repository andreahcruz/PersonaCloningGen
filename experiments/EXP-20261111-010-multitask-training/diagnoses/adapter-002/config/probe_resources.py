"""Read-only resource snapshot. Does not load a model or stop any process."""
import ctypes
import psutil

class Status(ctypes.Structure):
    _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in ['total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'extended']]

status = Status()
status.length = ctypes.sizeof(status)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
print('avail_gib', status.avail_phys / 1024 ** 3)
print('commit_ratio', (status.total_page - status.avail_page) / status.total_page)
for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
    name = (proc.info['name'] or '').lower()
    if 'python' in name:
        print(proc.info['pid'], name, ' '.join(proc.info['cmdline'] or [])[:300])
