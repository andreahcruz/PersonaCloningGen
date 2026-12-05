import yaml
"""Register current preflight evidence without claiming unexecuted training."""
import json,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'config'))
from prepare import REPO,sha,dump

assert not (R/'manifest.yaml').exists(), 'preserve registered experiment; do not re-register'
pins=json.loads((R/'config/pins.json').read_text())
inputs=json.loads((R/'raw/input_hashes_before.json').read_text())
inputs={k.replace(chr(92),chr(47)):v for k,v in inputs.items()}
packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(R/'config/packages.txt').write_text(packages,encoding='utf-8')
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
manifest={'experiment_id':R.name,'timestamp':datetime.now(timezone.utc).isoformat(),'status':'incomplete',
 'git':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'dirty':True,'branch':'codex/ft-mtask-01'},
 'execution_commands':['CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B '+str((R/'config/prepare.py').relative_to(REPO))],
 'data':{'source_manifest':'raw/length_eligible_ownership.jsonl','source_hashes':inputs,'processed_dataset_hash':'pending preparation','split_manifest_hash':inputs['experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl'],'gold_eval_hash':inputs['data/openai_ft/lemkin_gold_eval.jsonl']},
 'rag':{k:'n/a: retrieval off' for k in ['persona_profile_hash','chroma_collection','index_version_or_snapshot','embedding_model']},
 'model':{'model_name':pins['model_repo'],'model_or_adapter_hash':pins['files'],'config':'config/pins.json; no model loaded or training executed','random_seed':298},
 'evaluation':{'evaluator_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'profile':'october-2026.v1','judge_model':'n/a: no judge execution','judge_config':'prospective calibration required before scoring'},
 'environment':{'python_version':platform.python_version(),'package_snapshot':'config/packages.txt','hardware':{'gpu':gpu,'platform':platform.platform()}},
 'outputs':{'raw':'raw/','metrics':'metrics/','warnings_and_failures':'notes.md; metrics/preparation.json'},
 'authorization':'One run <=250 optimizer steps conditional on all pretraining gates; no automatic failure resume, deployment, dependencies or commits.'}
(R/'manifest.yaml').write_text(yaml.safe_dump(manifest,sort_keys=False,allow_unicode=True),encoding='utf-8')
(R/'notes.md').write_text('# Multi-task complete-document experiment\n\nCPU preflight in progress. No training, generation, or judging has run. All pretraining gates must pass. Frozen historical artifacts remain unchanged. See the attached request copied under config/authorization.txt for the exact scope.\n',encoding='utf-8')
