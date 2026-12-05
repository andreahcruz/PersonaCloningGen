"""Track only spawned descendants; creation times prevent PID-reuse mistakes."""
import psutil
from telemetry_v3 import process_memory

class OwnedTree:
    def __init__(self,pid):
        p=psutil.Process(pid);self.known={pid:p.create_time()};self.refresh()
    def living(self):
        rows=[]
        for pid,created in self.known.items():
            try:
                p=psutil.Process(pid)
                if p.create_time()==created and p.is_running():rows.append(p)
            except psutil.Error:pass
        return rows
    def refresh(self):
        for p in self.living():
            try:
                for child in p.children(recursive=True):self.known[child.pid]=child.create_time()
            except psutil.Error:pass
    def snapshots(self):
        self.refresh();return [process_memory(p.pid) for p in self.living()]
    def stop(self):
        self.refresh();owned=sorted(self.living(),key=lambda p:p.create_time(),reverse=True)
        for p in owned:
            try:p.terminate()
            except psutil.Error:pass
        _,alive=psutil.wait_procs(owned,timeout=3)
        for p in alive:
            try:
                if p.create_time()==self.known[p.pid]:p.kill()
            except psutil.Error:pass
        psutil.wait_procs(alive,timeout=3)
