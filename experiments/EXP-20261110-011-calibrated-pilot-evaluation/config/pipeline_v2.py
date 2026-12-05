"""Resume completed atomic cells; sequential jobs, stop on any failed job."""
import subprocess,sys
from common import R,obj,read,dump,cell_path

def run(label,workload,script,*args):
    status=R/'raw/jobs'/label/'status.json'
    if status.exists():
        assert obj(status)['status']=='PASS',('inspect failure; no automatic retry',label)
        return
    command=[sys.executable,'-B',str(R/'config/guard_v2.py'),label,workload,sys.executable,'-B',str(R/'config'/script),*args]
    subprocess.run(command,check=True)

def main():
    assert obj(R/'raw/jobs/calibration_attempt03/status.json')['status']=='PASS'
    subprocess.run([sys.executable,'-B',str(R/'config/calibration_gate.py')],check=True)
    for mode in ['fixed','completion']:
        for arm in ['M1','M0']:run(f'{mode}_{arm}_v2','generation','generate_v2.py',arm,mode)
    for category in sorted({x['category'] for x in read(R/'config/suite.jsonl')}):run(f'score_{category}_v2','judge','judge.py',category)
    dump(R/'metrics/pipeline_status.json',{'status':'PASS','note':'All inference jobs completed; analysis/report still required.'})

if __name__=='__main__':main()
