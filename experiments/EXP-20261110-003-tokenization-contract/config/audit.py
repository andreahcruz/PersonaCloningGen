import os,sys,json,subprocess,platform,hashlib,ast
from pathlib import Path
from datetime import datetime,timezone
REPO=Path(__file__).resolve().parents[3];sys.path.insert(0,str(REPO));os.chdir(REPO)
R=Path(__file__).resolve().parents[1]
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
from host_finetune import tokenization_contract as c
import yaml,torch
from transformers import AutoTokenizer
pins=json.loads(Path('experiments/EXP-20261108-006-instruction-readiness/config/pins.json').read_text())
assert all(c.sha(Path(pins['tokenizer_path'])/n)==h for n,h in pins['tokenizer_hashes'].items())
protected={str(p):c.sha(p) for root in ['experiments/EXP-20261109-001-long-context-feasibility','experiments/EXP-20261110-001-long-context-feasibility','experiments/EXP-20261110-002-long-context-feasibility','experiments/EXP-20261108-007-instruction-pair-v2','experiments/EXP-20261108-010-instruction-v2-train'] for p in Path(root).rglob('*') if p.is_file()}
(R/'raw/protected.json').write_text(json.dumps(protected,indent=2))
sources=[c.ROOT/'unsloth_compiled_cache/UnslothSFTTrainer.py',c.SITE/'unsloth_zoo/dataset_utils.py',c.SITE/'unsloth_zoo/training_utils.py',c.SITE/'trl/trainer/sft_trainer.py',c.SITE/'unsloth/utils/packing.py',c.ROOT/'host_finetune/tokenization_contract.py']
identities={str(p):c.sha(p) for p in sources};(R/'config/source_identity.json').write_text(json.dumps(identities,indent=2))
(R/'config/packages.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
manifest={'experiment_id':R.name,'timestamp':datetime.now(timezone.utc).isoformat(),'status':'running_cpu_audit','git':{'commit':commit,'dirty':True},'execution_commands':['PYTHONUTF8=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B '+str(__file__)],'data':{'source_manifest':'raw/protected.json','source_hashes':identities,'processed_dataset_hash':{str(n):c.sha(Path(f'experiments/EXP-20261110-002-long-context-feasibility/config/{n}/dataset.jsonl')) for n in [512,2048,4096,8192,16384]},'split_manifest_hash':{str(n):c.sha(Path(f'experiments/EXP-20261110-002-long-context-feasibility/config/{n}/splits.jsonl')) for n in [512,2048,4096,8192,16384]},'gold_eval_hash':c.sha(Path('data/openai_ft/lemkin_gold_eval.jsonl'))},'rag':{k:'n/a: no retrieval' for k in ['persona_profile_hash','chroma_collection','index_version_or_snapshot','embedding_model']},'model':{'model_name':pins['model_repo']+' tokenizer only; no model weights loaded','model_or_adapter_hash':pins['files'],'config':'CPU-only tokenizer and extracted preprocessing; proposed canonical-chat.v1 not activated for training','random_seed':'n/a: deterministic preprocessing'},'evaluation':{'evaluator_commit':commit,'judge_model':'n/a','judge_config':'n/a'},'environment':{'python_version':sys.version,'package_snapshot':'config/packages.txt','hardware':platform.platform()+' CPU; CUDA_VISIBLE_DEVICES=-1'},'outputs':{'raw':['raw/'],'metrics':['metrics/'],'warnings_and_failures':['AST-extracted unchanged function bodies with CPU-only holder, not complete Trainer or failed GPU worker reconstruction.','canonical-chat.v1 is an explicit proposed training-preprocessing correction; historical training remains unchanged.']}}
(R/'manifest.yaml').write_text(yaml.safe_dump(manifest,sort_keys=False),encoding='utf-8')
tok=AutoTokenizer.from_pretrained(pins['tokenizer_path'],local_files_only=True)
summary=[]
for limit in [512,2048,4096,8192,16384]:
 rows=[json.loads(s) for s in Path(f'experiments/EXP-20261110-002-long-context-feasibility/config/{limit}/dataset.jsonl').read_text(encoding='utf-8').splitlines()]
 for split,row in [('train',rows[0]),('validation',rows[-1])]:
  pair={}
  for mode in ['legacy-observed.v1','canonical-chat.v1']:
   record=c.prepare_fixture(tok,row,limit,mode)
   name=f'{limit}_{split}_{mode}'
   p=R/'raw'/f'{name}.json'
   try:c.capture_and_validate(record,tok,p);valid=True
   except ValueError:valid=False
   pair[mode]={'length':record['prepared_length'],'supervised':record['prepared_supervised'],'BOS_positions':record['special_positions']['BOS'],'strict_valid':valid,'collator':record['final_collator']}
  assert pair['canonical-chat.v1']['strict_valid'];assert not pair['legacy-observed.v1']['strict_valid'];assert pair['canonical-chat.v1']['supervised']==pair['legacy-observed.v1']['supervised']
  summary.append({'capacity':limit,'split':split,'source_line':row['source_line'],'results':pair})
assert not torch.cuda.is_initialized() and 'unsloth' not in sys.modules
(R/'metrics/fixtures.json').write_text(json.dumps(summary,indent=2))
assert all(c.sha(p)==h for p,h in protected.items())
(R/'raw/integrity_after.json').write_text(json.dumps({'protected_files':len(protected),'all_unchanged':True,'cuda_initialized':torch.cuda.is_initialized(),'unsloth_imported':'unsloth' in sys.modules},indent=2))
print(json.dumps(summary,indent=2))
