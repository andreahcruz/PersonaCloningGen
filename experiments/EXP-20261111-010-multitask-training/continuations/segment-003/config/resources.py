"""Isolated authorized bounded run; no full-training mode."""
import os,sys,json,time,hashlib,subprocess,platform,threading,math,ctypes,shutil,traceback,functools
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[3];sys.path.insert(0,str(REPO));os.chdir(REPO)
LIMITS=[512,2048,4096,8192,16384]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=str)+'\n',encoding='utf-8')
def read(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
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
   query=ctypes.c_void_p();assert pdh.PdhOpenQueryW(None,0,ctypes.byref(query))==0;counter=ctypes.c_void_p();assert pdh.PdhAddEnglishCounterW(query,r'\Memory\Pages Input/sec',0,ctypes.byref(counter))==0;PAGING=(query,counter);pdh.PdhCollectQueryData(query);return None
  query,counter=PAGING;pdh.PdhCollectQueryData(query);v=Value();code=pdh.PdhGetFormattedCounterValue(counter,0x200,None,ctypes.byref(v));return v.value if code==0 and v.status in (0,1) else None
 except Exception:return None

def resources():
 import psutil
 class M(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','extended']]
 m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
 g=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();used,total,util=map(float,g.split(','))
 sw=psutil.swap_memory()
 return {'time':time.time(),'gpu_used_mib':used,'gpu_total_mib':total,'gpu_util_pct':util,'ram_available_bytes':m.avail_phys,'ram_total_bytes':m.total_phys,'commit_used_bytes':m.total_page-m.avail_page,'commit_limit_bytes':m.total_page,'pagefile_used_bytes':sw.used,'page_in':sw.sin,'page_out':sw.sout,'disk_free_bytes':shutil.disk_usage(REPO).free,'pages_input_per_sec':paging_sample()}
def safe(r):return r['ram_available_bytes']>=4*1024**3 and r['gpu_total_mib']-r['gpu_used_mib']>=1536 and r['disk_free_bytes']>=4*1024**3 and r['commit_used_bytes']<=.9*r['commit_limit_bytes']
POLICY=json.loads((ROOT/'config/training_policy.json').read_text(encoding='utf-8'))
def _gpu_prediction(sample):
    headroom=sample['gpu_total_mib']-sample['gpu_used_mib']
    additional=max(0.0,POLICY['measured_peak_gpu_used_mib']-sample['gpu_used_mib'])
    return headroom-additional>=POLICY['gpu_headroom_mib']+POLICY['gpu_predictive_margin_mib']
def predictive_load(sample,checkpoint_bytes):
    reasons=[]
    need=POLICY['measured_restoration_load_drop_bytes']+POLICY['runtime_ram_floor_bytes']
    if sample['ram_available_bytes']<need:reasons.append({'gate':'predictive_load_ram','available':sample['ram_available_bytes'],'required':need})
    if not _gpu_prediction(sample):reasons.append('predictive_gpu')
    if not safe(sample):reasons.append('resource_safety_floor')
    reserve=POLICY['runtime_disk_floor_bytes']+POLICY['retained_checkpoint_copies']*checkpoint_bytes
    if sample['disk_free_bytes']<reserve:reasons.append({'gate':'checkpoint_storage','free':sample['disk_free_bytes'],'required':reserve})
    return reasons
def predictive_step(sample):
    reasons=[]
    need=POLICY['measured_post_checkpoint50_extra_bytes']+POLICY['runtime_ram_floor_bytes']
    if sample['ram_available_bytes']<need:reasons.append({'gate':'predictive_step_ram','available':sample['ram_available_bytes'],'required':need})
    if not _gpu_prediction(sample):reasons.append('predictive_gpu')
    if not safe(sample):reasons.append('resource_safety_floor')
    return reasons
