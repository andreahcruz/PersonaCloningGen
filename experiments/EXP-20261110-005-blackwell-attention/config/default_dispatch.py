import os,sys,json,warnings,runpy
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];os.chdir(REPO)
mon=runpy.run_path(str(REPO/'experiments/EXP-20261110-004-canonical-long-context-feasibility/config/run.py'));assert mon['safe'](mon['resources']())
import torch
import torch.nn.functional as F
results={}
def flags():return {'flash':torch.backends.cuda.flash_sdp_enabled(),'efficient':torch.backends.cuda.mem_efficient_sdp_enabled(),'math':torch.backends.cuda.math_sdp_enabled(),'cudnn':torch.backends.cuda.cudnn_sdp_enabled(),'priority':torch._C._get_sdp_priority_order()}
def replay(name):
 torch.manual_seed(298);q=torch.randn(1,512,32,128,device='cuda',dtype=torch.bfloat16).transpose(1,2).detach().requires_grad_();k=torch.randn(1,512,8,128,device='cuda',dtype=torch.bfloat16).transpose(1,2).detach().requires_grad_();v=torch.randn_like(k).detach().requires_grad_()
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
  y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True);y.float().square().mean().backward()
 names=sorted({e.name for e in prof.events()});results[name]={'flags':flags(),'attention_ops':[x for x in names if 'attention' in x.lower()]};torch.cuda.empty_cache()
replay('plain_pytorch_default')
from unsloth import FastLanguageModel
replay('after_unsloth_import_default')
(R/'metrics/default_dispatch.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
