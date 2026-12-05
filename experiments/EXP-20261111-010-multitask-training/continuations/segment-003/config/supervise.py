"""Detached supervisor. No 30-minute total cap and no automatic relaunch."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from resources import POLICY,dump,predictive_load,resources
from worker import frozen
R=Path(__file__).resolve().parents[1]
def conflicts(own):
    hits=[]
    for proc in psutil.process_iter(['pid','name','cmdline']):
        if proc.pid in own:continue
        cmd=' '.join(proc.info['cmdline'] or [])
        if 'EXP-20261111-010-multitask-training' in cmd and any(name in cmd for name in ('worker.py','supervise.py','finetune.py')):
            hits.append({'pid':proc.pid,'cmdline':cmd})
    return hits
def main():
    marker=R/'raw/launch_status.json';assert not marker.exists(),'one attempt only; no automatic restart'
    frozen();result={'status':'PREFLIGHT','model_worker_started':False};dump(marker,result)
    proc=None;started=None
    try:
        samples=[resources()];time.sleep(1);samples.append(resources())
        me=psutil.Process();own={me.pid,*[x.pid for x in me.parents()]}
        others=conflicts(own)
        checkpoint=R.parents[1]/'adapter/checkpoint-50'
        checkpoint_bytes=sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file())
        reasons=[]
        for sample in samples:reasons.extend(predictive_load(sample,checkpoint_bytes))
        if samples[-1]['pages_input_per_sec'] is None:reasons.append('paging_monitor_unavailable')
        if others:reasons.append({'gate':'conflicting_training_process','processes':others})
        dump(R/'raw/launch_preflight.json',{'samples':samples,'checkpoint_bytes':checkpoint_bytes,'conflicts':others,'failed':reasons,'policy':POLICY})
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
                dump(R/'raw/monitor_heartbeat.json',sample|{'pid':proc.pid,'elapsed_seconds':elapsed})
                paging=sample['pages_input_per_sec'];reason=None
                if paging is not None and paging>1000 and sample['gpu_util_pct']<10:paging_start=paging_start or time.monotonic()
                else:paging_start=None
                beat=R/'raw/progress_heartbeat.json'
                age=time.time()-json.loads(beat.read_text(encoding='utf-8'))['time'] if beat.exists() else elapsed
                if (R/'raw/STOP').exists() and 'stop_requested' not in result:result['stop_requested']=time.time()
                if not safe_sample(sample):reason='resource_safety_floor'
                elif paging is None:reason='paging_monitor_lost'
                elif age>POLICY['stall_heartbeat_seconds']:reason='stalled_heartbeat'
                elif elapsed>POLICY['overall_watchdog_seconds']:reason='overall_watchdog'
                elif paging_start and time.monotonic()-paging_start>30 and elapsed>120:reason='sustained_paging_low_gpu'
                elif result.get('stop_requested') and time.time()-result['stop_requested']>POLICY['external_shutdown_grace_seconds']:reason='external_shutdown_timeout'
                if reason:
                    result.update(status='STOPPED',stop_reason=reason,last_sample=sample)
                    parent=psutil.Process(proc.pid)
                    children=parent.children(recursive=True)
                    for child in reversed(children):child.terminate()
                    parent.terminate();psutil.wait_procs(children+[parent],timeout=10)
                    for child in children+[parent]:
                        if child.is_running():child.kill()
                    break
                time.sleep(2)
        proc.wait();log.close();result.update(returncode=proc.returncode,elapsed_seconds=time.monotonic()-started)
        if result['status']=='RUNNING':result['status']='COMPLETED' if proc.returncode==0 else 'FAILED'
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        if proc is not None and proc.poll() is None:
            parent=psutil.Process(proc.pid)
            for child in parent.children(recursive=True):child.terminate()
            parent.terminate();proc.wait()
        raise
    finally:dump(marker,result)
def safe_sample(sample):
    from resources import safe
    return safe(sample)
if __name__=='__main__':main()
