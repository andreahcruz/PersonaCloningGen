"""One bounded inference job, durable monitor and owned-server cleanup."""
import os,psutil,shutil,subprocess,sys,time
from common import R,obj,dump
from resources import resources,safe
from judge import api
def main(label,command,is_judge=False):
    directory=R/'raw/jobs'/label;assert not directory.exists(),'inspect durable state; never overwrite a prior job';directory.mkdir(parents=True)
    current=psutil.Process();own={current.pid,*[p.pid for p in current.parents()]};other=[p.info for p in psutil.process_iter(['pid','name','cmdline']) if p.pid not in own and 'python' in (p.info['name'] or '').lower()]
    pre=resources();dump(directory/'preflight.json',{'resources':pre,'other_python_jobs':other});assert not other and safe(pre) and pre['ram_available_bytes']>=16*1024**3,'startup gate failed'
    server=None;judge_started=False;result={'status':'FAIL','label':label};samples=[]
    try:
        if is_judge:
            try:api('/api/tags')
            except OSError:
                binary=shutil.which('ollama');assert binary,'no downloads or installs allowed';sl=(directory/'server.log').open('w',encoding='utf-8');server=subprocess.Popen([binary,'serve'],stdout=sl,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                for _ in range(30):
                    try:api('/api/tags');break
                    except OSError:time.sleep(1)
                else:raise RuntimeError('judge service unavailable')
            assert not api('/api/ps').get('models'),'do not compete with an externally loaded judge';judge_started=True
        log=(directory/'worker.log').open('w',encoding='utf-8');p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1'},creationflags=subprocess.CREATE_NO_WINDOW);start=time.monotonic();reason=None;paging=None
        while p.poll() is None:
            s=resources();samples.append(s);dump(directory/'monitor.json',{'pid':p.pid,'elapsed_seconds':time.monotonic()-start,'last_sample':s})
            if s.get('pages_input_per_sec') and s['pages_input_per_sec']>1000 and s['gpu_util_pct']<10:paging=paging or time.monotonic()
            else:paging=None
            if not safe(s):reason='resource safety floor'
            elif time.monotonic()-start>1800:reason='30 minute timeout'
            elif paging and time.monotonic()-paging>30 and time.monotonic()-start>120:reason='sustained paging degradation'
            if reason:p.terminate();break
            time.sleep(.5)
        p.wait();log.close();result.update(returncode=p.returncode,monitor_stop=reason,elapsed_seconds=time.monotonic()-start,status='PASS' if not p.returncode and not reason else 'INCONCLUSIVE' if reason=='30 minute timeout' else 'FAIL')
    finally:
        if judge_started:
            try:api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
            except OSError:pass
        if server is not None:server.terminate();server.wait();sl.close()
        dump(directory/'resources.json',samples);dump(directory/'status.json',result);print(result,flush=True)
    return result['status']=='PASS'
if __name__=='__main__':
    judgeflag=sys.argv[2]=='judge';raise SystemExit(0 if main(sys.argv[1],sys.argv[3:],judgeflag) else 1)
