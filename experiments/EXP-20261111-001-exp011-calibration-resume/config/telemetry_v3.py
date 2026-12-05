"""Read-only Windows memory accounting; RSS is not unique physical RAM."""
import os,time,psutil
from continuation import V,dump
from resources import resources as original_resources

def process_memory(pid):
    try:
        p=psutil.Process(pid);m=p.memory_info()
        return {'pid':pid,'name':p.name(),'create_time':p.create_time(),'working_set_bytes':m.rss,'private_commit_bytes':getattr(m,'private',None),'pagefile_bytes':getattr(m,'pagefile',None),'virtual_bytes':m.vms}
    except (psutil.Error,OSError) as e:return {'pid':pid,'unavailable':repr(e)}

def desktop_snapshot():
    rows=[process_memory(p.pid) for p in psutil.process_iter()]
    return sorted([r for r in rows if 'working_set_bytes' in r],key=lambda x:x['private_commit_bytes'] or x['working_set_bytes'],reverse=True)[:20]

def resources():
    r=original_resources();r['supervisor_process']=process_memory(os.getpid())
    pid=os.environ.get('EXP011_OBSERVED_WORKER')
    if pid:r['worker_process']=process_memory(int(pid))
    return r

def phase(name,**metadata):
    directory=os.environ.get('EXP011_JOB_DIR')
    if directory:
        from pathlib import Path
        r=resources();dump(Path(directory)/f'phase_{name}.json',{'phase':name,'resources':r,'worker_process':process_memory(os.getpid()),'top_processes':desktop_snapshot(),**metadata})
