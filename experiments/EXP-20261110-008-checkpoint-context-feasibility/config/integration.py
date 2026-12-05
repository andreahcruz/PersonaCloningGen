"""Explicit canonical-chat.v1 adapter for this experiment only."""
import json,hashlib,copy
from datasets import Dataset
from host_finetune import tokenization_contract as contract

def tokenize_dataset(dataset,tokenizer,capacity):
 rows=[]
 for row in dataset:
  ids=tokenizer(row['text'],add_special_tokens=False)['input_ids']
  if len(ids)>capacity:raise ValueError('refusing target truncation')
  if ids.count(tokenizer.bos_token_id)!=1 or ids[0]!=tokenizer.bos_token_id:raise ValueError('canonical BOS contract')
  if ids[-1]!=tokenizer.convert_tokens_to_ids('<|eot_id|>'):raise ValueError('canonical ending')
  rows.append({'input_ids':ids})  # provenance remains in isolated dataset/split manifests, not tensor columns
 return Dataset.from_list(rows)

def verify_batch(batch,expected,tokenizer,path):
 r=copy.deepcopy(expected)
 r['batch']={k:v.detach().cpu().tolist() for k,v in batch.items() if hasattr(v,'detach') and k in ['input_ids','labels','attention_mask','position_ids','packed_seq_lengths']}
 r['prepared_ids']=r['batch']['input_ids'][0];r['prepared_labels']=r['batch']['labels'][0]
 r['prepared_length']=len(r['prepared_ids']);r['prepared_supervised']=sum(x!=-100 for x in r['prepared_labels'])
 contract.capture_and_validate(r,tokenizer,path)
 return {'input_ids_sha256':hashlib.sha256(json.dumps(r['prepared_ids']).encode()).hexdigest(),'labels_sha256':hashlib.sha256(json.dumps(r['prepared_labels']).encode()).hexdigest(),'attention_mask_sha256':hashlib.sha256(json.dumps(r['batch'].get('attention_mask')).encode()).hexdigest(),'length':r['prepared_length'],'supervised_tokens':r['prepared_supervised'],'BOS_positions':[i for i,t in enumerate(r['prepared_ids']) if t==tokenizer.bos_token_id],'device':str(batch['input_ids'].device)}
