"""Single training launch with unchanged EXP010 safety floors and 30min cap."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from resources import resources,safe,dump
from worker import frozen
R=Path(__file__).resolve().parents[1]
def main():
    marker=R/'raw/launch_status.json';assert not marker.exists(),'one attempt only; no automatic restart'
    frozen();result={'status':'PREFLIGHT','model_worker_started':False};dump(marker,result)
    proc=None;started=None
    try:
        samples=[resources()];time.sleep(1);samples.append(resources())
        me=psutil.Process();own={me.pid,*[x.pid for x in me.parents()]}
        others=[p.info for p in psutil.process_iter(['pid','name','cmdline']) if p.pid not in own and 'python' in (p.info['name'] or '').lower()]
        dump(R/'raw/launch_preflight.json',{'samples':samples,'other_python_jobs':others})
        reasons=[]
        if min(x['ram_available_bytes'] for x in samples)<16*1024**3:reasons.append('startup_ram')
        if any(not safe(x) for x in samples):reasons.append('resource_safety_floor')
        if samples[-1]['pages_input_per_sec'] is None:reasons.append('paging_monitor_unavailable')
        if others:reasons.append('conflicting_python_process')
        if reasons:result.update(status='BLOCKED',failed_gates=reasons);return
        log=(R/'raw/training.log').open('w',encoding='utf-8')
        env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'};env.pop('CUDA_VISIBLE_DEVICES',None)
        proc=subprocess.Popen([sys.executable,'-B',str(R/'config/worker.py')],stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        started=time.monotonic();paging_start=None;result.update(status='RUNNING',model_worker_started=True,pid=proc.pid);dump(marker,result)
        with (R/'raw/resource_monitor.jsonl').open('w',encoding='utf-8') as telemetry:
            while proc.poll() is None:
                sample=resources();elapsed=time.monotonic()-started;sample['elapsed_seconds']=elapsed
                sample['checkpoint_bytes']=sum(p.stat().st_size for folder in ['adapter','best_checkpoint','best_pending'] for p in (R/folder).rglob('*') if p.is_file())
                telemetry.write(json.dumps(sample)+'\n');telemetry.flush()
                dump(R/'raw/monitor_heartbeat.json',sample|{'pid':proc.pid})
                paging=sample['pages_input_per_sec'];reason=None
                if paging is not None and paging>1000 and sample['gpu_util_pct']<10:paging_start=paging_start or time.monotonic()
                else:paging_start=None
                if not safe(sample):reason='resource_safety_floor'
                elif paging is None:reason='paging_monitor_lost'
                elif elapsed>1800:reason='30_minute_runtime_limit'
                elif paging_start and time.monotonic()-paging_start>30 and elapsed>120:reason='sustained_paging_low_gpu'
                if reason:
                    result.update(status='STOPPED',stop_reason=reason,last_sample=sample)
                    # Only the process tree launched by this supervisor.
                    parent=psutil.Process(proc.pid)
                    children=parent.children(recursive=True)
                    for child in reversed(children):child.terminate()
                    parent.terminate();psutil.wait_procs(children+[parent],timeout=10)
                    for child in children+[parent]:
                        if child.is_running():child.kill()
                    break
                time.sleep(.5)
        proc.wait();log.close();result.update(returncode=proc.returncode,elapsed_seconds=time.monotonic()-started)
        if result['status']=='RUNNING':result['status']='COMPLETED' if proc.returncode==0 else 'FAILED'
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        if proc is not None and proc.poll() is None:
            parent=psutil.Process(proc.pid)
            for child in parent.children(recursive=True):child.terminate()
            parent.terminate();proc.wait()
        raise
    finally:dump(marker,result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
