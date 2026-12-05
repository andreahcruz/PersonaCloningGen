"""Bounded native PyTorch SDPA eligibility and training-kernel probes; no model."""
import os,sys,json,time,warnings,gc,runpy,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];os.chdir(REPO)
monitor=runpy.run_path(str(REPO/'experiments/EXP-20261110-004-canonical-long-context-feasibility/config/run.py'))
resource=monitor['resources'];safe=monitor['safe'];dump=monitor['dump']
pre=resource();assert safe(pre);dump(R/'raw/probe_preflight.json',pre)
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa
assert torch.cuda.get_device_capability()==(12,0)
torch.manual_seed(298)

def tensors(length,expanded=False):
 q=torch.randn(1,length,32,128,device='cuda',dtype=torch.bfloat16).transpose(1,2).detach().requires_grad_()
 k=torch.randn(1,length,8,128,device='cuda',dtype=torch.bfloat16).transpose(1,2)
 v=torch.randn_like(k)
 if expanded:k=k.repeat_interleave(4,dim=1);v=v.repeat_interleave(4,dim=1)
 return q,k.detach().requires_grad_(),v.detach().requires_grad_()

def one(backend,form):
 length=512;q,k,v=tensors(length,form=='expanded_kv');mask=torch.ones(length,length,device='cuda',dtype=torch.bool).tril()[None,None] if form=='explicit_causal_mask' else None
 kwargs={'attn_mask':mask,'is_causal':mask is None,'enable_gqa':form!='expanded_kv','dropout_p':0.0}
 result={'backend':str(backend),'form':form,'Q':{'shape':list(q.shape),'stride':list(q.stride()),'dtype':str(q.dtype)},'K':{'shape':list(k.shape),'stride':list(k.stride())},'mask':None if mask is None else {'shape':list(mask.shape),'stride':list(mask.stride()),'dtype':str(mask.dtype)},'causal':kwargs['is_causal'],'GQA':kwargs['enable_gqa']}
 try:
  params=torch.backends.cuda.SDPAParams(q,k,v,mask,0.0,kwargs['is_causal'],kwargs['enable_gqa'])
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always');result['eligibility']={name:fn(params,debug=True) for name,fn in [('flash',torch.backends.cuda.can_use_flash_attention),('efficient',torch.backends.cuda.can_use_efficient_attention),('cudnn',torch.backends.cuda.can_use_cudnn_attention)]};result['eligibility_warnings']=[str(w.message) for w in ws]
  # Independent math reference at small shape; compare both outputs and Q/K/V gradients.
  with sdpa_kernel(SDPBackend.MATH):ref=sdpa(q,k,v,**kwargs);ref.float().square().mean().backward()
  reference=ref.detach().clone();grads=[x.grad.detach().clone() for x in [q,k,v]]
  for x in [q,k,v]:x.grad=None
  del ref
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always')
   with sdpa_kernel(backend):out=sdpa(q,k,v,**kwargs);out.float().square().mean().backward()
   result['execution_warnings']=[str(w.message) for w in ws]
  torch.cuda.synchronize();result['unprofiled_seconds']=time.perf_counter()-start;result['unprofiled_peak_allocated']=torch.cuda.max_memory_allocated();result['unprofiled_peak_reserved']=torch.cuda.max_memory_reserved()
  result['output_max_abs_error']=(out-reference).abs().max().item();result['output_relative_rms']=((out-reference).float().square().mean()/reference.float().square().mean()).sqrt().item()
  result['gradient_relative_rms']=[((x.grad-g).float().square().mean()/g.float().square().mean()).sqrt().item() for x,g in zip([q,k,v],grads)]
  assert result['output_relative_rms']<.02 and max(result['gradient_relative_rms'])<.05
  assert all(torch.isfinite(x.grad).all().item() and x.grad.abs().max().item()>0 for x in [q,k,v])
  del out,reference,grads
  for x in [q,k,v]:x.grad=None
  torch.cuda.reset_peak_memory_stats()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
   with sdpa_kernel(backend):out=sdpa(q,k,v,**kwargs);out.float().square().mean().backward()
  torch.cuda.synchronize();names=sorted({e.name for e in prof.events()});result['profiled_attention_operators']=[n for n in names if any(s in n.lower() for s in ['attention','fmha','flash','cudnn'])];result['profiled_peak_allocated']=torch.cuda.max_memory_allocated();assert not any('_attention_math' in n for n in names),'forced backend fell back to math';result['status']='PASS'
 except Exception as e:result.update(status='REJECTED',error=repr(e),traceback=traceback.format_exc())
 return result

results=[]
for form in ['explicit_causal_mask','causal_flag','expanded_kv']:
 for backend in [SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION]:
  assert safe(resource());r=one(backend,form);results.append(r);dump(R/'metrics/native_probes.json',{'torch':torch.__version__,'cuda_build':torch.version.cuda,'capability':torch.cuda.get_device_capability(),'flash_compiled':torch.backends.cuda.is_flash_attention_available(),'results':results});print(form,str(backend),r['status'],r.get('error',''),flush=True);gc.collect();torch.cuda.empty_cache()
dump(R/'raw/probe_after.json',resource())
