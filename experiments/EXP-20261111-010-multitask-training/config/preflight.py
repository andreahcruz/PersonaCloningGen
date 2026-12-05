"""Frozen-input and resource gate only; never loads a model or starts training."""
import collections,importlib.util,json,platform,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
import yaml
R=Path(__file__).resolve().parents[1];REPO=R.parents[1]
DATA=REPO/'experiments/EXP-20261111-007-multitask-preparation-repair'
READY=REPO/'experiments/EXP-20261111-008-multitask-readiness'
assert not (R/'metrics/preflight.json').exists(),'preserve failed or completed preflight; no automatic retry'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ready=module('readiness',READY/'config/readiness.py')
monitor=module('training_resources',REPO/'experiments/EXP-20261110-010-full-document-pilot/config/resources.py')
expected=json.loads((READY/'raw/exp007_preservation.json').read_text())
actual={p:ready.sha(DATA/p) for p in expected};assert actual==expected,'frozen input mismatch'
plan=ready.read_jsonl(DATA/'config/proposed_exposure_plan.jsonl')
counts=collections.Counter(x['task'] for x in plan);sources=collections.Counter(x['source'] for x in plan)
assert counts=={'complete_article':1600,'complete_short':1000,'opening':800,'continuation':600},counts
assert sources=={'blog':3000,'linkedin':300,'x':700},sources
ready.dump(R/'raw/input_verification.json',{'expected':expected,'actual':actual,'status':'PASS','task_counts':dict(counts),'source_counts':dict(sources),'sampling_sha256':ready.sha(DATA/'config/proposed_exposure_plan.jsonl')})
samples=[]
for i in range(3):
    samples.append(monitor.resources())
    if i<2:time.sleep(1)
ready.dump(R/'raw/resource_preflight.json',samples)
ram=min(x['ram_available_bytes'] for x in samples);gate=16*1024**3
storage=json.loads((READY/'metrics/storage.json').read_text())
failures=[]
if ram<gate:failures.append('startup_ram')
if any(not monitor.safe(x) for x in samples):failures.append('runtime_safety_floor')
if min(x['disk_free_bytes'] for x in samples)<=2*storage['peak_bytes']:failures.append('checkpoint_storage')
if samples[-1]['pages_input_per_sec'] is None:failures.append('paging_monitor_unavailable')
result={'status':'FAIL' if failures else 'PASS','failed_gates':failures,'model_loaded':False,'training_started':False,'optimizer_steps':0,'ram_available_min_bytes':ram,'ram_gate_bytes':gate,'ram_shortfall_bytes':max(0,gate-ram),'checkpoint_peak_budget_bytes':storage['peak_bytes'],'candidate_hashes':'PASS','sampling_hash':ready.sha(DATA/'config/proposed_exposure_plan.jsonl')}
ready.dump(R/'metrics/preflight.json',result)
m=yaml.safe_load((READY/'manifest.yaml').read_text(encoding='utf-8'))
m.update(experiment_id=R.name,timestamp=datetime.now(timezone.utc).isoformat(),status='preflight_'+result['status'].lower(),execution_commands=['host_finetune/.venv/Scripts/python.exe -B '+str((R/'config/preflight.py').relative_to(REPO))])
m['environment']['hardware']['current_resource_samples']='raw/resource_preflight.json';m['outputs']['warnings_and_failures']='metrics/preflight.json; final_report.md'
m['model']['config']='Frozen EXP007 proposed_model.json; new adapter path in this experiment only, not initialized during preflight'
m['authorization']='One fresh adapter training run <=250steps; no automatic restart, generation, dependencies, deployment, commit or push'
(R/'manifest.yaml').write_text(yaml.safe_dump(m,sort_keys=False,allow_unicode=True),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)
