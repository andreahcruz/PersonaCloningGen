"""Bounded base-only inference qualification; no evaluation cell duplication."""
import gc,hashlib,time
from retry_context import R as Q,obj,read,dump,atomic,verify
from retry_context import Q as PRIOR
from telemetry_v3 import phase
from runtime_retry import load

def main():
    verify();phase('before_load');model,tok,backend=load('M0');phase('after_load')
    import torch
    from transformers import set_seed
    try:
        for case in [case for case in obj(PRIOR/'config/prompts.json') if case['id']=='resource_short']:
            path=Q/'raw/retry_outputs'/(case['id']+'.json');assert not path.exists(),'no automatic retry'
            set_seed(case['seed']);text=tok.apply_chat_template([{'role':'user','content':case['prompt']}],tokenize=False,add_generation_prompt=True)
            encoded=tok(text,add_special_tokens=False,return_tensors='pt').to(model.device);n=encoded['input_ids'].shape[1]
            assert int((encoded['input_ids']==tok.bos_token_id).sum())==1 and n+case['budget']<=16384
            terminal=sorted({tok.eos_token_id,tok.convert_tokens_to_ids('<|eot_id|>')});torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            with backend.native_cudnn_attention(),torch.inference_mode():result=model.generate(**encoded,max_new_tokens=case['budget'],do_sample=True,temperature=.7,top_p=.9,repetition_penalty=1.15,eos_token_id=terminal,pad_token_id=tok.pad_token_id,use_cache=True)
            torch.cuda.synchronize();seconds=time.perf_counter()-start;ids=result[0,n:].detach().cpu().tolist();assert ids
            atomic(path,{'qualification_only':True,'case':case,'text':tok.decode(ids,skip_special_tokens=True),'input_tokens':n,'output_tokens':len(ids),'output_ids':ids,'terminal_ids':terminal,'final_token':ids[-1],'cap_terminated':len(ids)>=case['budget'] and ids[-1] not in terminal,'seconds':seconds,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()})
            del encoded,result;phase(case['id']+'_complete')
    finally:
        phase('before_cleanup');del model,tok,backend;gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.ipc_collect();gc.collect();phase('after_cleanup')

if __name__=='__main__':main()
