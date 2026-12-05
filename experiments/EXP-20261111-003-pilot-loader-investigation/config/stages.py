"""Lightweight metadata/counter snapshots only; no tensor copies or profiler."""
import os
from pathlib import Path
from retry_context import R,dump
from telemetry_v3 import resources,process_memory

def snapshot(name,model=None):
    import torch
    row={'stage':name,'resources':resources(),'actual_interpreter':process_memory(os.getpid())}
    if torch.cuda.is_initialized():
        row['cuda']={'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved(),'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}
    if model is not None:
        row['model']={'class':type(model).__name__,'is_loaded_in_4bit':getattr(model,'is_loaded_in_4bit',None),'hf_device_map':getattr(model,'hf_device_map',None),'parameters':[{'name':n,'dtype':str(p.dtype),'device':str(p.device),'shape':list(p.shape),'numel':p.numel(),'class':type(p).__name__,'requires_grad':p.requires_grad} for n,p in model.named_parameters()]}
    directory=Path(os.environ.get('EXP011_JOB_DIR',str(R/'raw')))
    dump(directory/f'loader_{name}.json',row)
