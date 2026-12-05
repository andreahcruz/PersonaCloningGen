"""Unchanged generation loop; validate atomic cells and reuse model across modes."""
import gc,sys
from execution import E,V,PARENT,obj,read,sha,atomic,cell_path,verify
from telemetry_v3 import phase
import generation_v3 as original

CASES={x['id']:x for x in read(PARENT/'config/suite.jsonl')}

def validate_cell(c):
    case=CASES[c['case_id']];mode=c['mode'];arm=c['blind_id']
    assert arm in ['M0','M1'] and mode in ['fixed','completion']
    assert c['family_id']==case['group_id'] and c['seed']==case['seed']
    assert c['protocol_sha256']==sha(PARENT/'config/protocol.json') and c['budget']==case[mode+'_budget']
    assert c['text'].strip() and 0<c['output_tokens']==len(c['output_ids'])<=c['budget']
    assert c['final_token_id']==c['output_ids'][-1]
    assert c['ended_on_eot']==(c['final_token_id']==c['eot_token_id']) and c['ended_on_eos']==(c['final_token_id']==c['eos_token_id'])
    assert c['cap_terminated']==(c['output_tokens']>=c['budget'] and not(c['ended_on_eot'] or c['ended_on_eos']))
    expected=obj(PARENT/'config/model_identity.json')['adapter_sha256'] if arm=='M0' else None
    assert c['adapter_identity']==expected
    counterpart=cell_path(mode,'M1' if arm=='M0' else 'M0',case['id'])
    if counterpart.exists():assert c['input_ids_sha256']==obj(counterpart)['input_ids_sha256']

def checked_atomic(path,value):
    validate_cell(value)
    assert path==cell_path(value['mode'],value['blind_id'],value['case_id'])
    assert V/'raw/generations' in path.parents,'new cells only in continuation'
    atomic(path,value)
    print(f"Completed {value['blind_id']}/{value['mode']}/{value['case_id']}: {value['output_tokens']}tokens, {value['stop_reason']}, {value['tokens_per_second']:.1f}tok/s",flush=True)

def main(arm):
    verify();pending=[]
    for case in CASES.values():
        for mode in ['fixed','completion']:
            if case[mode+'_budget'] is None:continue
            path=cell_path(mode,arm,case['id'])
            if path.exists():validate_cell(obj(path))
            else:pending.append(path)
    assert pending,'no loading a completed arm'
    original.atomic=checked_atomic
    if arm=='M0':
        from runtime_retry import load
    else:
        from runtime_v2 import load
    phase('before_load',pending_cells=len(pending));model,tok,backend=load(arm);phase('after_load')
    try:
        for mode in ['fixed','completion']:original.generate_cells(arm,mode,model,tok,backend)
    finally:
        phase('before_cleanup');del model,tok,backend;gc.collect()
        import torch
        torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.ipc_collect();gc.collect();phase('after_cleanup')

if __name__=='__main__':main(sys.argv[1])
