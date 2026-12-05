"""Detached supervisor for segment-004. No total-runtime cap and no automatic relaunch."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from resources import POLICY,Pressure,dump,launch_disk_ok,resources
from schedule import main as cpu_schedule
from worker import PROTECTED,frozen,directory_size
R=Path(__file__).resolve().parents[1]
def conflicts(own):
    hits=[]
    for proc in psutil.process_iter(['pid','name','cmdline']):
        if proc.pid in own:continue
        cmd=' '.join(proc.info['cmdline'] or [])
        if 'EXP-20261111-010-multitask-training' in cmd and any(name in cmd for name in ('worker.py','supervise.py','finetune.py')):
            hits.append({'pid':proc.pid,'cmdline':cmd})
    return hits
def parent_chain(pid):
    chain=[];proc=psutil.Process(pid)
    while True:
        parent=proc.parent()
        if parent is None:break
        chain.append({'pid':parent.pid,'name':parent.name()});proc=parent
        if len(chain)>8:break
    return chain
def finalize(result):
    rows=[]
    monitor=R/'raw/resource_monitor.jsonl'
    if monitor.exists():
        rows=[json.loads(line) for line in monitor.read_text(encoding='utf-8').splitlines() if line.strip()]
    training={}
    if (R/'metrics/training.json').exists():training=json.loads((R/'metrics/training.json').read_text(encoding='utf-8'))
    progress={}
    if (R/'metrics/progress.json').exists():progress=json.loads((R/'metrics/progress.json').read_text(encoding='utf-8'))
    peaks={}
    if rows:
        peaks={'samples':len(rows),'elapsed_seconds':rows[-1].get('elapsed_seconds'),'available_before':rows[0]['ram_available_bytes'],'minimum_available_ram':min(x['ram_available_bytes'] for x in rows),'peak_host_consumption':max(x['ram_total_bytes']-x['ram_available_bytes'] for x in rows),'peak_commit_fraction':max(x['commit_fraction'] for x in rows),'peak_pages_input_per_sec':max((x['pages_input_per_sec'] or 0) for x in rows),'minimum_disk_free':min(x['disk_free_bytes'] for x in rows),'peak_gpu_used_mib':max(x['gpu_used_mib'] for x in rows),'minimum_gpu_headroom_mib':min(x['gpu_headroom_mib'] for x in rows),'peak_worker_rss':max((x.get('worker_rss_bytes') or 0) for x in rows)}
    summary={'supervisor_status':result.get('status'),'stop_reason':result.get('stop_reason') or training.get('stop_reason'),'returncode':result.get('returncode'),'training_status':training.get('status'),'global_step':training.get('optimizer_steps',progress.get('global_step')),'segment_steps':training.get('segment_optimizer_steps'),'cumulative_examples':training.get('cumulative_examples',progress.get('cursor')),'new_supervised_tokens':training.get('new_supervised_tokens'),'cumulative_supervised_tokens':training.get('cumulative_supervised_tokens'),'tokens_per_second':training.get('tokens_per_second'),'duration_seconds':training.get('duration_seconds'),'evaluations':training.get('evaluations',progress.get('evaluations')),'checkpoints':training.get('checkpoints'),'best_checkpoint':training.get('best_checkpoint'),'final_adapter_sha256':training.get('final_adapter_sha256'),'final_checkpoint':training.get('final_checkpoint'),'resources':peaks,'error':training.get('error')}
    dump(R/'metrics/completion.json',summary)
    lines=['# Segment-004 continuation from checkpoint 100','',f"Supervisor status: {summary['supervisor_status']}. Training status: {summary['training_status']}.",f"Stop reason: {summary['stop_reason']}.",f"Global optimizer step: {summary['global_step']}. Segment steps: {summary['segment_steps']}. Cumulative examples: {summary['cumulative_examples']}.",f"New supervised tokens: {summary['new_supervised_tokens']}. Cumulative supervised tokens: {summary['cumulative_supervised_tokens']}.",f"Tokens/second: {summary['tokens_per_second']}. Duration seconds: {summary['duration_seconds']}.",'Validation losses: '+', '.join(f"{x.get('step')}={x.get('loss')}" for x in (summary['evaluations'] or [])),f"Best checkpoint: {summary['best_checkpoint']}.",f"Final checkpoint: {summary['final_checkpoint']}. Final adapter sha256: {summary['final_adapter_sha256']}.",f"Checkpoint records: {summary['checkpoints']}.",f"Resource peaks: {summary['resources']}.",'Checkpoint 100 remains at continuations/segment-003/adapter/checkpoint-100.','The original run_protocol.json resource floors were not rewritten. This run uses config/training_policy.json.','Validation remains the frozen 16 short/medium rows.']
    if summary.get('error'):lines+=['',str(summary['error'])]
    (R/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    marker=R/'raw/launch_status.json';assert not marker.exists(),'one attempt only; no automatic restart'
    frozen();result={'status':'PREFLIGHT','model_worker_started':False,'parent_chain':parent_chain(os.getpid())};dump(marker,result)
    proc=None
    try:
        schedule_result=cpu_schedule();dump(R/'raw/schedule_cpu_check.json',schedule_result)
        resources();samples=[resources()];time.sleep(1);samples.append(resources())
        me=psutil.Process();own={me.pid,*[x.pid for x in me.parents()]}
        others=conflicts(own)
        checkpoint_bytes=directory_size(PROTECTED)
        reasons=[]
        if any(not launch_disk_ok(x['disk_free_bytes'],checkpoint_bytes) for x in samples):reasons.append({'gate':'checkpoint_disk','bytes':checkpoint_bytes,'free':min(x['disk_free_bytes'] for x in samples)})
        if samples[-1]['pages_input_per_sec'] is None:reasons.append('hard_fault_monitor_unavailable')
        if others:reasons.append({'gate':'conflicting_training_process','processes':others})
        if not PROTECTED.is_dir():reasons.append('checkpoint_100_missing')
        dump(R/'raw/launch_preflight.json',{'samples':samples,'checkpoint_bytes':checkpoint_bytes,'conflicts':others,'failed':reasons,'policy':POLICY,'schedule':schedule_result})
        if reasons:result.update(status='BLOCKED',failed_gates=reasons);return
        log=(R/'raw/training.log').open('w',encoding='utf-8')
        env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'};env.pop('CUDA_VISIBLE_DEVICES',None)
        proc=subprocess.Popen([sys.executable,'-B',str(R/'config/worker.py')],stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        started=time.monotonic();pressure=Pressure();result.update(status='RUNNING',model_worker_started=True,pid=proc.pid,worker_parent_chain=parent_chain(proc.pid));dump(marker,result)
        warnings=R/'raw/resource_warnings.jsonl'
        with (R/'raw/resource_monitor.jsonl').open('w',encoding='utf-8') as telemetry,warnings.open('w',encoding='utf-8') as warn:
            while proc.poll() is None:
                loop=time.monotonic();sample=resources(proc.pid);sample['elapsed_seconds']=loop-started
                sample['checkpoint_bytes']=sum(p.stat().st_size for folder in ['adapter','best_checkpoint','best_pending'] for p in (R/folder).rglob('*') if p.is_file())
                telemetry.write(json.dumps(sample)+'\n');telemetry.flush()
                dump(R/'raw/monitor_heartbeat.json',sample|{'pid':proc.pid})
                noted,reason=pressure.update(sample,loop)
                if noted:warn.write(json.dumps({'time':sample['time'],'warnings':noted,'available':sample['ram_available_bytes'],'commit_fraction':sample['commit_fraction'],'pages_input_per_sec':sample['pages_input_per_sec']})+'\n');warn.flush()
                beat=R/'raw/progress_heartbeat.json'
                age=time.time()-json.loads(beat.read_text(encoding='utf-8'))['time'] if beat.exists() else sample['elapsed_seconds']
                if (R/'raw/STOP').exists() and 'stop_requested' not in result:result['stop_requested']=time.time()
                if (R/'raw/allocation_failure.json').exists():reason=reason or 'allocation_failure'
                elif age>POLICY['stall_heartbeat_seconds']:reason='stalled_heartbeat'
                elif result.get('stop_requested') and time.time()-result['stop_requested']>900:reason='external_shutdown_timeout'
                if reason:
                    result.update(status='STOPPED',stop_reason=reason,last_sample=sample)
                    parent=psutil.Process(proc.pid);children=parent.children(recursive=True)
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
    finally:
        dump(marker,result);finalize(result)
if __name__=='__main__':main()
