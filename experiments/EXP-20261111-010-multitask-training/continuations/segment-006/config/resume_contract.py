"""Full-state equality and RNG preservation; no model/Unsloth imports."""
import random
import numpy as np
import torch
def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def load_rng(path):
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))]):
        return torch.load(path,map_location='cpu',weights_only=True)
def capture_rng(cuda=True):
    out={'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.random.get_rng_state()}
    if cuda:out['cuda']=torch.cuda.random.get_rng_state_all()
    return out
def normalize_rng(state):
    out=dict(state)
    if 'cuda' in out and not isinstance(out['cuda'],list):out['cuda']=[out['cuda']]
    return out
def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.random.set_rng_state(state['cpu'])
    if 'cuda' in state:torch.cuda.random.set_rng_state_all(normalize_rng(state)['cuda'])
def resume_offset(step,accumulation,batch):
    assert step==100 and accumulation==16 and batch==1
    return step*accumulation*batch
def boundary_save_due(elapsed,at_optimizer_boundary,already_saved):
    # Proposed only, not wired into this segment. Keep five minutes to save/exit.
    return at_optimizer_boundary and not already_saved and elapsed>=1500
