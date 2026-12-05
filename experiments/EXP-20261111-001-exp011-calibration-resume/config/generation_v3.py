import hashlib,sys,time
from continuation import PARENT as R,V,obj,read,sha,atomic,cell_path,verify
from telemetry_v3 import phase
from runtime_v2 import load
def generate_cells(blind_id,mode,model,tok,backend):
    assert mode in ['fixed','completion']
    import torch
    from transformers import set_seed
    protocol=obj(R/'config/protocol.json');identity=obj(R/'config/model_identity.json')
    for case in read(R/'config/suite.jsonl'):
        budget=case['fixed_budget'] if mode=='fixed' else case['completion_budget']
        if budget is None:continue
        dest=cell_path(mode,blind_id,case['id'])
        if dest.exists():
            old=obj(dest);assert old['case_id']==case['id'] and old['blind_id']==blind_id and old['protocol_sha256']==sha(R/'config/protocol.json');continue
        set_seed(case['seed']);text=tok.apply_chat_template([{'role':'user','content':case['prompt']}],tokenize=False,add_generation_prompt=True)
        encoded=tok(text,add_special_tokens=False,return_tensors='pt').to(model.device);n=encoded['input_ids'].shape[1]
        assert int((encoded['input_ids']==tok.bos_token_id).sum())==1 and n+budget<=16384
        terminal=set([tok.eos_token_id,tok.convert_tokens_to_ids('<|eot_id|>')]);torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        with backend.native_cudnn_attention(),torch.inference_mode():
            result=model.generate(**encoded,max_new_tokens=budget,do_sample=True,temperature=.7,top_p=.9,repetition_penalty=1.15,eos_token_id=sorted(terminal),pad_token_id=tok.pad_token_id,use_cache=True)
        torch.cuda.synchronize();seconds=time.perf_counter()-start;ids=result[0,n:].detach().cpu().tolist();last=ids[-1] if ids else None
        eot=last==tok.convert_tokens_to_ids('<|eot_id|>');eos=last==tok.eos_token_id;cap=len(ids)>=budget and not(eot or eos)
        stop='eot' if eot else 'eos' if eos else 'max_new_tokens' if cap else 'other'
        atomic(dest,{'case_id':case['id'],'family_id':case['group_id'],'blind_id':blind_id,'mode':mode,'seed':case['seed'],'protocol_sha256':sha(R/'config/protocol.json'),'text':tok.decode(ids,skip_special_tokens=True),'input_tokens':n,'input_ids_sha256':hashlib.sha256(str(encoded['input_ids'].detach().cpu().tolist()).encode()).hexdigest(),'output_tokens':len(ids),'output_ids':ids,'final_token_id':last,'eos_token_id':tok.eos_token_id,'eot_token_id':tok.convert_tokens_to_ids('<|eot_id|>'),'ended_on_eot':eot,'ended_on_eos':eos,'cap_terminated':cap,'stop_reason':stop,'budget':budget,'seconds':seconds,'tokens_per_second':len(ids)/seconds,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'adapter_identity':identity['adapter_sha256'] if obj(R/'config/private_arm_key.json')[blind_id]=='adapter' else None})
def main(blind_id):
    import gc
    verify();cases=read(R/'config/suite.jsonl')
    pending=[(mode,c['id']) for c in cases for mode in ['fixed','completion'] if c[mode+'_budget'] is not None and not cell_path(mode,blind_id,c['id']).exists()]
    assert pending,'no model loading for a completed arm'
    phase('before_load',pending_cells=len(pending));model,tok,backend=load(blind_id);phase('after_load')
    try:
        for mode in ['fixed','completion']:generate_cells(blind_id,mode,model,tok,backend)
    finally:
        phase('before_cleanup');del model,tok,backend;gc.collect()
        import torch
        torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.ipc_collect();gc.collect();phase('after_cleanup')
if __name__=='__main__':main(sys.argv[1])
