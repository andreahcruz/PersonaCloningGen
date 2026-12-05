"""CPU-only checkpoint inspection. No model creation, state restoration or training."""
import collections,hashlib,json,os,random,sys
from datetime import datetime,timezone
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
OUT=Path(__file__).resolve().parent;R=OUT.parent;REPO=R.parents[1]
assert not (OUT/'checkpoint_review.json').exists(),'preserve inspection evidence'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,default=str)+'\n',encoding='utf-8')
checkpoint=R/'adapter/checkpoint-50';best=R/'best_checkpoint'
protected=[p for folder in [checkpoint,best,R/'raw',R/'metrics',R/'config'] for p in folder.rglob('*') if p.is_file()]
before={str(p.relative_to(R)):sha(p) for p in protected};dump(OUT/'protected_hashes_before.json',before)
import numpy as np
import torch
from safetensors.torch import load_file
weights=load_file(str(checkpoint/'adapter_model.safetensors'),device='cpu')
finite=all(torch.isfinite(t).all().item() for t in weights.values())
optimizer=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True)
scheduler=torch.load(checkpoint/'scheduler.pt',map_location='cpu',weights_only=True)
state=json.loads((checkpoint/'trainer_state.json').read_text())
args=json.loads((checkpoint/'training_args.json').read_text())['config']
safe=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))]
unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint/'rng_state.pth')
with torch.serialization.safe_globals(safe):rng=torch.load(checkpoint/'rng_state.pth',map_location='cpu',weights_only=True)
# Validate format on isolated CPU generators only; do not touch global/device RNG.
random.Random().setstate(rng['python']);np.random.RandomState().set_state(rng['numpy']);torch.Generator(device='cpu').set_state(rng['cpu'])
cuda=rng.get('cuda');cuda_states=cuda if isinstance(cuda,list) else [cuda]
assert cuda is not None and all(isinstance(x,torch.Tensor) and x.dtype==torch.uint8 and x.numel()>0 for x in cuda_states)
optsteps=collections.Counter(int(v['step'].item() if isinstance(v['step'],torch.Tensor) else v['step']) for v in optimizer['state'].values())
nonfinite=[]
for pid,entry in optimizer['state'].items():
    for key,value in entry.items():
        if isinstance(value,torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():nonfinite.append((pid,key))
assert finite and not nonfinite and set(optsteps)=={50} and scheduler['last_epoch']==50 and state['global_step']==50
same={p.name:sha(p)==sha(best/p.name) for p in checkpoint.iterdir() if p.is_file()};assert all(same.values())
progress=json.loads((R/'metrics/progress.json').read_text());launch=json.loads((R/'raw/launch_status.json').read_text())
with (R/'raw/resource_monitor.jsonl').open() as f:monitor=[json.loads(line) for line in f]
first=next(x['elapsed_seconds'] for x in monitor if x['checkpoint_bytes']>0)
complete=next(x['elapsed_seconds'] for x in monitor if x['checkpoint_bytes']>=sum(p.stat().st_size for folder in [checkpoint,best] for p in folder.iterdir() if p.is_file()))
plan=[]
with (REPO/'experiments/EXP-20261111-007-multitask-preparation-repair/config/proposed_exposure_plan.jsonl').open() as f:plan=[json.loads(s) for s in f]
batches=progress['batches'];offset=state['global_step']*args['gradient_accumulation_steps'];assert offset==800
assert [b['document_id'] for b in batches]==[x['row_id'] for x in plan[:len(batches)]]
frozen=json.loads((R/'config/frozen.json').read_text());assert all(sha(REPO/p)==h for p,h in frozen.items())
result={'observed_at_utc':datetime.now(timezone.utc).isoformat(),'worker_status':launch['status'],'stop_reason':launch['stop_reason'],'returncode':launch['returncode'],'latest_completed_optimizer_step':progress['optimizer_steps'],'latest_saved_optimizer_step':50,'recorded_examples':len(batches),'recorded_supervised_tokens':sum(x['supervised_tokens'] for x in batches),'checkpoint_examples':offset,'checkpoint_supervised_tokens':sum(x['supervised_tokens'] for x in batches[:offset]),'unsaved_completed_steps':progress['optimizer_steps']-50,'unsaved_completed_examples':len(batches)-offset,'partial_next_step':'unknown; in-memory partial microbatches may have occurred before termination',
 'adapter':{'sha256':sha(checkpoint/'adapter_model.safetensors'),'tensors':len(weights),'parameters':sum(t.numel() for t in weights.values()),'dtypes':dict(collections.Counter(str(t.dtype) for t in weights.values())),'all_finite':finite,'original_runtime_reload_validation_loss':progress['checkpoints'][0]['reloaded_loss']},
 'optimizer':{'state_entries':len(optimizer['state']),'param_group_count':len(optimizer['param_groups']),'state_step_counts':dict(optsteps),'nonfinite_state':nonfinite,'deserialized_cpu_only':True,'loaded_into_optimizer_during_original_reload':False},
 'scheduler':{'state':scheduler,'deserialized_cpu_only':True,'loaded_into_scheduler_during_original_reload':False},
 'gradient_scaler':{'bf16':args['bf16'],'fp16':args['fp16'],'scaler_file_present':(checkpoint/'scaler.pt').exists(),'interpretation':'BF16 does not require FP16 GradScaler; absent scaler file is expected.'},
 'rng':{'keys':list(rng),'python_numpy_cpu_formats_valid':True,'cuda_state_lengths':[x.numel() for x in cuda_states],'cuda_format_only_not_restored':True,'pickle_globals':unsafe,'original_runtime_reload_restored_rng':False},
 'sampler':{'kind':'SequentialSampler over frozen4000visit plan','ignore_data_skip':args['ignore_data_skip'],'trainer_global_step':state['global_step'],'epoch':state['epoch'],'next_zero_based_plan_index':offset,'next_row':plan[offset],'separate_sampler_state_file':False,'recoverability':'derive800 consumed microbatches from50steps*16; restore custom cursor to800 while Trainer skips800 via ignore_data_skip=False; do not slice AND skip'},
 'accumulated_progress':{'boundary':'checkpoint is at optimizer boundary; no partial gradients needed there','custom_state_persisted_in_trainer_state':list(state.get('stateful_callbacks',{})),'custom_state_missing':['cursor','best_loss','postwarm_losses','increases','exposure report counters'],'external_reconstruction':'step50 checkpoint/progress validation record and frozen plan supply values; current worker resets these and is not resume-ready'},
 'checkpoint_copy_hash_equality':same,'first_checkpoint_bytes_elapsed_seconds':first,'checkpoint_and_best_copy_complete_elapsed_seconds':complete,'timeout_seconds':1800,'timeout_before_first_checkpoint_in_this_run':False,'timeout_before_first_checkpoint_possible_by_design':True,'original_reload_scope':'Adapter tensors reapplied to already-loaded model and validation loss matched; optimizer/scheduler parsed, not restored; RNG/sampler/custom callbacks not resume-tested.',
 'recovery_verdict':'checkpoint50 contains structurally valid recovery state; end-to-end restart not validated and existing worker cannot be safely relaunched unchanged','model_loaded':False,'training_started':False,'cuda_initialized':torch.cuda.is_initialized()}
assert not torch.cuda.is_initialized()
after={str(p.relative_to(R)):sha(p) for p in protected};assert before==after
result['protected_files_unchanged']=len(before);dump(OUT/'checkpoint_review.json',result);print(json.dumps(result,indent=2,default=str))
