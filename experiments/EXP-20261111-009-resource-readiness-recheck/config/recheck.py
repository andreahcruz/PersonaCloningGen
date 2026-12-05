"""Read-only resource refresh. No tokenizer, model, trainer or judge imports."""
import importlib.util,json,platform,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
import yaml
R=Path(__file__).resolve().parents[1];REPO=R.parents[1]
PREV=REPO/'experiments/EXP-20261111-008-multitask-readiness'
DATA=REPO/'experiments/EXP-20261111-007-multitask-preparation-repair'
assert not (R/'metrics/readiness.json').exists(),'preserve completed refresh'
spec=importlib.util.spec_from_file_location('prior_readiness',PREV/'config/readiness.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
expected=json.loads((PREV/'raw/exp007_preservation.json').read_text())
actual={name:prior.sha(DATA/name) for name in expected}
mismatches=[name for name in expected if actual[name]!=expected[name]]
prior.dump(R/'raw/candidate_integrity.json',{'status':'FAIL' if mismatches else 'PASS','expected':expected,'actual':actual,'mismatches':mismatches})
samples=[]
for i in range(3):
    samples.append({'timestamp':datetime.now(timezone.utc).isoformat(),**prior.resources()})
    if i<2:time.sleep(1)
prior.dump(R/'raw/resource_samples.json',samples)
storage=json.loads((PREV/'metrics/storage.json').read_text())
ram=min(s['ram_available_bytes'] for s in samples);disk=min(s['disk_free_bytes'] for s in samples)
blockers=[]
if mismatches:blockers.append('candidate_integrity')
if ram<prior.RAM_GATE:blockers.append('startup_ram')
if disk<=2*storage['peak_bytes']:blockers.append('checkpoint_storage')
result={'status':'FAIL' if blockers else 'PASS','scope':'EXP008 readiness gates refreshed; no GPU behavior reverified','blockers':blockers,'ram_available_min_bytes':ram,'ram_available_min_gib':ram/1024**3,'ram_gate_bytes':prior.RAM_GATE,'ram_shortfall_bytes':max(0,prior.RAM_GATE-ram),'disk_free_min_bytes':disk,'checkpoint_peak_budget_bytes':storage['peak_bytes'],'storage_required_margin_multiplier':2,'candidate_hashes_pass':not mismatches,'training_started':False,'model_loaded':False,'prior_limitations':['No independent long validation band; unchanged EXP008 policy treats this as a limitation, not a correctness blocker.','54 uncertain records remain excluded.'],'samples':3}
prior.dump(R/'metrics/readiness.json',result)
manifest=yaml.safe_load((PREV/'manifest.yaml').read_text(encoding='utf-8'))
manifest.update(experiment_id=R.name,timestamp=datetime.now(timezone.utc).isoformat(),status='resource_recheck_'+result['status'].lower(),execution_commands=['CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B '+str((R/'config/recheck.py').relative_to(REPO))])
manifest['environment']['python_version']=platform.python_version()
manifest['environment']['hardware']['gpu_query_current']=samples[-1]['gpu_query']
manifest['outputs']['warnings_and_failures']='metrics/readiness.json; final_report.md'
manifest['execution_notes']='A stale preparation launch was refused by the existing-output guard before any dataset write. Its log and newly generated inventory files were relocated here; frozen EXP007 evidence hashes match EXP008.'
(R/'manifest.yaml').write_text(yaml.safe_dump(manifest,sort_keys=False,allow_unicode=True),encoding='utf-8')
report=f'''# Resource readiness recheck — {result['status']}

Minimum available RAM over three fresh samples: **{ram/1024**3:.3f} GiB**, against the unchanged **16 GiB** gate. Shortfall: **{max(0,prior.RAM_GATE-ram)/1024**3:.3f} GiB**.

Free disk: {disk/1024**3:.3f} GiB. Existing full-checkpoint peak budget: {storage['peak_bytes']/1024**3:.3f} GiB; the required 2× margin {'passes' if disk>2*storage['peak_bytes'] else 'fails'}.

All {len(expected)} frozen EXP007 evidence hashes {'match' if not mismatches else 'DO NOT MATCH'} the EXP008 baseline. The dataset was not rebuilt. Blockers: {', '.join(blockers) or 'none in this readiness refresh'}.

This is a resource/readiness refresh, not a GPU qualification or training run. No model, tokenizer, trainer or judge was loaded. The long-validation coverage limitation and 54 withheld uncertain records remain unchanged.

The live handoff had advanced beyond the earlier chat context. An attempted stale preparation invocation was refused immediately by its existing-output guard. Its new log and inventories were moved into this experiment; existing EXP007 files were not overwritten. See `raw/prepare.log` and `raw/candidate_integrity.json`.
'''
(R/'final_report.md').write_text(report,encoding='utf-8');(R/'notes.md').write_text(report,encoding='utf-8')
print(json.dumps(result,indent=2))
