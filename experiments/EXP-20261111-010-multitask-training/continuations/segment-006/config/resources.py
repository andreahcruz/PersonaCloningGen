"""Resource samples and the approved pressure policy. Fixed reserve floors are not stops."""
import ctypes,hashlib,json,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[3]
POLICY=json.loads((ROOT/'config/training_policy.json').read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=str)+'\n',encoding='utf-8')
PAGING=None
def paging_sample():
    global PAGING
    try:
        from ctypes import wintypes
        pdh=ctypes.windll.pdh
        pdh.PdhOpenQueryW.argtypes=[ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhAddEnglishCounterW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
        pdh.PdhCollectQueryData.argtypes=[ctypes.c_void_p]
        class Value(ctypes.Structure):_fields_=[('status',wintypes.DWORD),('value',ctypes.c_double)]
        pdh.PdhGetFormattedCounterValue.argtypes=[ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p,ctypes.POINTER(Value)]
        if PAGING is None:
            query=ctypes.c_void_p();assert pdh.PdhOpenQueryW(None,0,ctypes.byref(query))==0
            counter=ctypes.c_void_p();assert pdh.PdhAddEnglishCounterW(query,r'\Memory\Pages Input/sec',0,ctypes.byref(counter))==0
            PAGING=(query,counter);pdh.PdhCollectQueryData(query);return None
        query,counter=PAGING;pdh.PdhCollectQueryData(query);v=Value();code=pdh.PdhGetFormattedCounterValue(counter,0x200,None,ctypes.byref(v))
        return v.value if code==0 and v.status in (0,1) else None
    except Exception:
        return None
def resources(pid=None):
    import psutil
    class M(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','extended']]
    m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    g=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    used,total,util=map(float,g.split(','))
    sw=psutil.swap_memory()
    out={'time':time.time(),'gpu_used_mib':used,'gpu_total_mib':total,'gpu_headroom_mib':total-used,'gpu_util_pct':util,'ram_available_bytes':m.avail_phys,'ram_total_bytes':m.total_phys,'commit_used_bytes':m.total_page-m.avail_page,'commit_limit_bytes':m.total_page,'commit_fraction':(m.total_page-m.avail_page)/m.total_page,'pagefile_used_bytes':sw.used,'disk_free_bytes':shutil.disk_usage(REPO).free,'pages_input_per_sec':paging_sample()}
    if pid:
        try:out['worker_rss_bytes']=psutil.Process(pid).memory_info().rss
        except Exception:out['worker_rss_bytes']=None
    return out
def checkpoint_reserve(checkpoint_bytes):
    return checkpoint_bytes*2+POLICY['log_margin_bytes']
def launch_disk_ok(free_bytes,checkpoint_bytes):
    return free_bytes>=checkpoint_bytes*4+POLICY['log_margin_bytes']
class Pressure:
    """Warnings are recorded. Stops require sustained pressure or a real failure."""
    def __init__(self):
        self.emergency_since=None;self.thrash_since=None;self.commit_since=None;self.delay_since=None;self.last_loop=None
    def update(self,sample,now):
        warnings=[];reason=None
        avail=sample['ram_available_bytes'];pages=sample['pages_input_per_sec'];commit=sample['commit_fraction']
        if avail<POLICY['ram_warn_bytes']:warnings.append('available_ram_below_1gib')
        if commit>POLICY['commit_warn_fraction']:warnings.append('commit_above_90_percent')
        if pages is not None and pages>POLICY['thrash_pages_input_per_sec'] and avail>=POLICY['thrash_requires_available_below_bytes']:
            warnings.append('hard_fault_spike')
        if avail<POLICY['ram_emergency_bytes']:
            self.emergency_since=self.emergency_since or now
            if now-self.emergency_since>=POLICY['ram_emergency_sustain_seconds']:reason='critical_ram_pressure'
        else:self.emergency_since=None
        if pages is not None and pages>POLICY['thrash_pages_input_per_sec'] and avail<POLICY['thrash_requires_available_below_bytes']:
            self.thrash_since=self.thrash_since or now
            if now-self.thrash_since>=POLICY['thrash_sustain_seconds']:reason='sustained_memory_thrashing'
        else:self.thrash_since=None
        if commit>POLICY['commit_critical_fraction']:
            self.commit_since=self.commit_since or now
            if now-self.commit_since>=POLICY['commit_critical_sustain_seconds']:reason='critical_commit_exhaustion'
        else:self.commit_since=None
        delayed=self.last_loop is not None and now-self.last_loop>POLICY['monitor_delay_seconds']
        if delayed and pages is not None and pages>POLICY['thrash_pages_input_per_sec']:
            self.delay_since=self.delay_since or now
            if now-self.delay_since>=POLICY['unresponsive_sustain_seconds']:reason='sustained_system_unresponsive'
        else:self.delay_since=None
        self.last_loop=now
        return warnings,reason
