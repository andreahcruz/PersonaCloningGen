import os,sys,json,copy
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path.insert(0,str(REPO));os.chdir(REPO)
from integration import tokenize_dataset,verify_batch
from host_finetune import tokenization_contract as c
from host_finetune.llama_chat_format import training_text_from_row,unsloth_response_markers
from transformers import AutoTokenizer
from datasets import Dataset
from types import SimpleNamespace
import torch
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
t=AutoTokenizer.from_pretrained('host_finetune/output/lemkin_lora_relabel',local_files_only=True);checks=[]
for limit in [512,2048,4096,8192,16384]:
 rows=[json.loads(s) for s in Path(f'experiments/EXP-20261110-002-long-context-feasibility/config/{limit}/dataset.jsonl').read_text(encoding='utf-8').splitlines()]
 for split,row in [('train',rows[0]),('validation',rows[-1])]:
  text=training_text_from_row(t,row['instruction'],row['input'],row['output']);ds=tokenize_dataset(Dataset.from_list([{'text':text,'source':'blog'}]),t,limit)
  expected=c.prepare_fixture(t,row,limit,'canonical-chat.v1');c.validate(expected,t)
  prepare,mask=c.installed_functions();holder=SimpleNamespace(args=SimpleNamespace(max_length=limit,dataset_text_field='text',dataset_num_proc=None,packing=False,padding_free=True),processing_class=t)
  holder.train_dataset=prepare(holder,ds,t,holder.args,False,None,'integrated CPU');holder.eval_dataset=holder.train_dataset
  user,assistant=unsloth_response_markers(t);mask(holder,instruction_part=user,response_part=assistant,num_proc=None)
  batch=holder.data_collator([holder.train_dataset[0]]);fingerprint=verify_batch(batch,expected,t,R/'raw'/f'{limit}_{split}_cpu_batch.json');checks.append({'limit':limit,'split':split,**fingerprint})
  bad={k:v.clone() for k,v in batch.items()};bad['labels'][0,expected['assistant_start']]=-100
  try:verify_batch(bad,expected,t,R/'raw'/f'{limit}_{split}_rejected_batch.json')
  except ValueError:pass
  else:raise AssertionError('guard accepted missing target')
 try:tokenize_dataset(Dataset.from_list([{'text':text}]),t,2)
 except ValueError:pass
 else:raise AssertionError('truncation not rejected')
assert not torch.cuda.is_initialized() and 'unsloth' not in sys.modules
(R/'metrics/cpu_integration.json').write_text(json.dumps({'status':'PASS','fixtures':checks,'negative_cases':'PASS','CUDA_initialized':False},indent=2))
print('10 integrated CPU fixtures and negative batch/truncation checks PASS')
