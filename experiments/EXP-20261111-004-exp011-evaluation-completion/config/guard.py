"""Single owned inference worker with durable resource supervision; no retries."""
import os,psutil,shutil,subprocess,sys,time
from execution import E as R,Q,PARENT,obj,dump,verify as frozen,sha
from telemetry_v3 import resources,desktop_snapshot
from policy_v2 import check,P
from owned_tree import OwnedTree
from judge import api
from worker_conflicts import model_worker,gpu_model_workers

def main(label,workload,command):
    kind=workload;assert kind in ['pilot','base','judge'];workload='judge' if kind=='judge' else 'generation';frozen()
    directory=R/'raw/jobs'/label;assert not directory.exists(),'preserve previous job';directory.mkdir(parents=True);dump(directory/'desktop_before.json',desktop_snapshot())
    current=psutil.Process();own={current.pid,*[p.pid for p in current.parents()]}
    other=[p.info for p in psutil.process_iter(['pid','name','cmdline']) if p.pid not in own and model_worker(p.info)]
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    loaded=[]
    try:loaded=api('/api/ps').get('models',[])
    except OSError:pass
    # First PDH reading needs a second sample; observe startup paging without loading.
    resources();time.sleep(1);pre=resources();reasons=check(pre,workload,True)
    historical_increment={'pilot':11291,'base':6098,'judge':11600}[kind];predicted_peak=pre['gpu_used_mib']+historical_increment;predicted_headroom=pre['gpu_total_mib']-predicted_peak
    if predicted_headroom<1536+512:reasons.append('predicted loading headroom below floor plus512MiB planning margin')
    if other:reasons.append('conflicting model/Python worker')
    if gpu_model_workers(gpu):reasons.append('existing GPU model process; inspect before proceeding')
    if loaded:reasons.append('existing loaded judge/model')
    if pre['pages_input_per_sec'] is None:reasons.append('paging telemetry unavailable')
    dump(directory/'preflight.json',{'resources':pre,'other_python_jobs':other,'gpu_compute_apps':gpu,'loaded_models':loaded,'policy_sha256':sha(PARENT/'config/resource_policy_v2.json'),'reasons':reasons,'command':command,'predicted_peak_mib':predicted_peak,'predicted_headroom_mib':predicted_headroom,'prediction_scope':'Historical device-wide increment; conditional estimate, not a guarantee'})
    result={'status':'BLOCKED_PRESTART' if reasons else 'FAIL','label':label,'workload':workload,'kind':kind,'reasons':reasons};samples=[];server=None;sl=None;p=None;log=None;judge_owned=False;tree=None
    if reasons:dump(directory/'status.json',result);print(result,flush=True);return False
    try:
        if workload=='judge':
            try:api('/api/tags')
            except OSError:
                binary=shutil.which('ollama');assert binary,'no installation allowed'
                sl=(directory/'server.log').open('w',encoding='utf-8');server=subprocess.Popen([binary,'serve'],stdout=sl,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                for _ in range(30):
                    try:api('/api/tags');break
                    except OSError:time.sleep(1)
                else:raise RuntimeError('judge unavailable')
            assert not api('/api/ps').get('models');judge_owned=True
        log=(directory/'worker.log').open('w',encoding='utf-8')
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1','EXP011_JOB_DIR':str(directory)},creationflags=subprocess.CREATE_NO_WINDOW)
        tree=OwnedTree(p.pid);os.environ['EXP011_OBSERVED_WORKER']=str(p.pid);start=time.monotonic();paging=None;reason=None;last_desktop=0
        while p.poll() is None:
            s=resources();s['worker_process_tree']=tree.snapshots();
            if s['worker_process_tree']:s['worker_process']=max(s['worker_process_tree'],key=lambda x:x.get('private_commit_bytes') or 0)
            samples.append(s);elapsed=time.monotonic()-start
            dump(directory/'monitor.json',{'pid':p.pid,'elapsed_seconds':elapsed,'last_sample':s})
            if elapsed-last_desktop>=5:
                dump(directory/f'desktop_{int(elapsed):04d}.json',desktop_snapshot());last_desktop=elapsed
            faults=check(s,workload)
            excessive=s.get('pages_input_per_sec') is not None and s['pages_input_per_sec']>P['paging_pages_per_second'] and s['gpu_util_pct']<10
            paging=(paging or time.monotonic()) if excessive else None
            if faults:reason='; '.join(faults)
            elif s.get('pages_input_per_sec') is None:reason='lost paging telemetry'
            elif elapsed>P['max_job_seconds']:reason='30 minute timeout'
            elif paging and time.monotonic()-paging>P['paging_sustained_seconds'] and elapsed>P['paging_startup_seconds']:reason='sustained paging degradation'
            if reason:
                # Atomic finished cells survive; only this experiment-owned worker is released.
                tree.stop();break
            time.sleep(.5)
        p.wait();result.update(returncode=p.returncode,monitor_stop=reason,elapsed_seconds=time.monotonic()-start,status='PASS' if not p.returncode and not reason else 'INCONCLUSIVE' if reason=='30 minute timeout' else 'FAIL')
    except Exception as exc:result['error']=repr(exc)
    finally:
        if tree is not None and tree.living():tree.stop()
        if p is not None:p.wait()
        if log:log.close()
        if judge_owned:
            try:api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
            except OSError:pass
        if server is not None:server.terminate();server.wait();sl.close()
        recovery=[]
        for delay in [0,1,2,2,5,5]:
            time.sleep(delay);recovery.append(resources())
        dump(directory/'reclamation.json',recovery);dump(directory/'desktop_after.json',desktop_snapshot())
        dump(directory/'resources.json',samples);dump(directory/'status.json',result);print(result,flush=True)
    return result['status']=='PASS'

if __name__=='__main__':raise SystemExit(0 if main(sys.argv[1],sys.argv[2],sys.argv[3:]) else 1)
