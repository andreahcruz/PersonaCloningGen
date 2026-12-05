"""Run only the authorized pilot; persistent telemetry and first-failure stop."""
import ctypes,json,os,psutil,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[1]
from resources import resources,safe
from pilot_worker import frozen,read,dump
from eval_worker import api
def jobs():
    me=psutil.Process();own={me.pid,*[p.pid for p in me.parents()]}
    return [p.info for p in psutil.process_iter(['pid','name','cmdline']) if p.pid not in own and 'python' in (p.info['name'] or '').lower()]
def main():
    frozen();attempt=R/'raw'/f'execution_attempt_{len(list((R/"raw").glob("execution_attempt_*")))+1:03d}';attempt.mkdir()
    result={'status':'INCONCLUSIVE','phases':[]};server=None;judge_started=False
    try:
        suite=read(R/'config/evaluation_suite.jsonl')
        for phase,command in [('base_generation',[sys.executable,'-B',str(R/'config/eval_worker.py'),'unchanged_base']),('training',[sys.executable,'-B',str(R/'config/pilot_worker.py')]),('pilot_generation',[sys.executable,'-B',str(R/'config/eval_worker.py'),'pilot']),('judging',[sys.executable,'-B',str(R/'config/eval_worker.py'),'judge'])]:
            if phase.endswith('generation'):
                arm='unchanged_base' if phase.startswith('base') else 'pilot'
                if len(list((R/'raw/generations'/arm).glob('*.json')))==len(suite):continue
            elif phase=='training' and (R/'metrics/training.json').exists():
                saved=json.loads((R/'metrics/training.json').read_text());assert saved['status']=='PASS','preserve failed training; no automatic retry'
                continue
            elif phase=='judging' and len(list((R/'raw/judgments').glob('*.json')))==len(suite):continue
            pre=resources();other=jobs();dump(attempt/f'{phase}_preflight.json',{'resources':pre,'other_python_jobs':other})
            if other or not safe(pre) or pre['ram_available_bytes']<16*1024**3:
                result.update(status='BLOCKED',reason='startup resources or conflicting process',pending_phase=phase);break
            if phase=='judging':
                try:api('/api/tags')
                except OSError:
                    binary=shutil.which('ollama');assert binary,'installed Ollama required; no dependency/model downloads'
                    serverlog=(attempt/'ollama_server.log').open('w',encoding='utf-8')
                    server=subprocess.Popen([binary,'serve'],stdout=serverlog,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                    for _ in range(30):
                        try:api('/api/tags');break
                        except OSError:time.sleep(1)
                    else:raise RuntimeError('local judge server unavailable')
                assert not api('/api/ps').get('models'),'do not compete with a pre-existing loaded Ollama model'
                judge_started=True
            logfile=(attempt/f'{phase}.log').open('w',encoding='utf-8')
            proc=subprocess.Popen(command,stdout=logfile,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'},creationflags=subprocess.CREATE_NO_WINDOW)
            samples=[];started=time.monotonic();reason=None;paging_start=None
            while proc.poll() is None:
                sample=resources();samples.append(sample)
                # Persist while running so a lost chat can inspect monitor freshness.
                dump(attempt/f'{phase}_monitor.json',{'pid':proc.pid,'started':started,'last_sample':sample,'elapsed_seconds':time.monotonic()-started})
                if sample.get('pages_input_per_sec',0) and sample['pages_input_per_sec']>1000 and sample['gpu_util_pct']<10:
                    paging_start=paging_start or time.monotonic()
                else:paging_start=None
                if not safe(sample):reason='resource safety floor'
                elif time.monotonic()-started>1800:reason='30 minute timeout'
                elif paging_start and time.monotonic()-paging_start>30 and time.monotonic()-started>120:reason='sustained paging with low GPU utilization'
                if reason:proc.terminate();break
                time.sleep(.5)
            proc.wait();logfile.close();dump(attempt/f'{phase}_resources.json',samples)
            item={'phase':phase,'returncode':proc.returncode,'monitor_stop':reason,'elapsed_seconds':time.monotonic()-started};result['phases'].append(item)
            if reason or proc.returncode:
                result.update(status='INCONCLUSIVE' if reason=='30 minute timeout' else 'FAIL',pending_phase=phase);break
        else:result['status']='EXECUTED_PENDING_ANALYSIS'
    except Exception as exc:
        result.update(status='FAIL',error=repr(exc));raise
    finally:
        if judge_started:
            try:api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
            except OSError:pass
        if server is not None:
            server.terminate();server.wait();serverlog.close()
        dump(attempt/'status.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
