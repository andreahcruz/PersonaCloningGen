"""Materialize frozen plan verbatim for the existing trainer; no data construction."""
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1]
sys.path.insert(0,str(REPO))
from resources import sha,dump
DATA=REPO/'experiments/EXP-20261111-007-multitask-preparation-repair'
def read(p):
    with Path(p).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def jsonl(p,rs):
    with Path(p).open('w',encoding='utf-8') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def main():
    assert not (R/'config/execution_dataset.jsonl').exists()
    pool={x['id']:x for x in read(DATA/'config/admitted_task_pool.jsonl')}
    plan=read(DATA/'config/proposed_exposure_plan.jsonl');rows=[pool[x['row_id']] for x in plan]
    assert len(rows)==4000 and len({x['id'] for x in rows})==4000
    docs={x['id']:x for x in read(DATA/'config/admitted_documents.jsonl')}
    for v in read(DATA/'config/validation_proposal.jsonl'):
        d=docs[v['id']];assert d['split']=='validation' and d['group_id']==v['group_id']
        rows.append({'id':d['id']+':validation','document_id':d['id']+':validation','source_document_id':d['id'],'group_id':d['group_id'],'split':'validation','source':d['source'],'instruction':d['instruction'],'input':'','output':d['body'],'task':'validation','tokens':d['tokens'],'supervised_tokens':d['supervised_tokens']})
    assert len(rows)==4016
    jsonl(R/'config/execution_dataset.jsonl',rows)
    jsonl(R/'config/execution_splits.jsonl',[{'record_type':'meta','dataset_sha256':sha(R/'config/execution_dataset.jsonl'),'n_rows':len(rows)}]+[{'row_index':i,'split':r['split'],'group_id':r['group_id']} for i,r in enumerate(rows)])
    env=json.loads((REPO/'experiments/EXP-20261110-010-full-document-pilot/config/environment.json').read_text())
    env.update(FINETUNE_DATASET=str(R/'config/execution_dataset.jsonl'),SPLIT_MANIFEST=str(R/'config/execution_splits.jsonl'),ADAPTER_DIR=str(R/'adapter'),MAX_STEPS='250',EVAL_STEPS='50',SAVE_STEPS='50',SAVE_TOTAL_LIMIT='3',RESUME_FROM_CHECKPOINT='',LOAD_BEST_MODEL_AT_END='0')
    dump(R/'config/environment.json',env)
    dump(R/'config/run_protocol.json',{'max_steps':250,'eval_save_steps':50,'warmup_steps':8,'max_runtime_seconds':1800,'sampling':'frozen sequential plan; no shuffling or second epoch','validation':'16 unchanged EXP007 stratified examples; mean per-example evaluation loss, same as EXP010','loss':'unchanged installed supervised-token normalization per16-example accumulation window; runtime denominator checks','selection':'best strictly lower post-update validation loss; ties retain earlier checkpoint; initial baseline not an adapter candidate','early_stop':'two consecutive strict validation increases among post-warmup scheduled evaluations; baseline excluded','retention':'three resumable recovery checkpoints, separate best full checkpoint, at most one temporary copy','safety':{'startup_ram_gib':16,'runtime_ram_gib':4,'gpu_headroom_mib':1536,'commit_max_fraction':.9,'disk_floor_gib':4,'paging':'pages_input/sec>1000 with GPUutil<10 for>30seconds after120second startup','no_retry':True}})
    print('Staged frozen4000train+16validation rows verbatim.')
if __name__=='__main__':main()
