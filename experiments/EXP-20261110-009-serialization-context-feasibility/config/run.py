"""Isolated authorized bounded run; no full-training mode."""
import os,sys,json,time,hashlib,subprocess,platform,threading,math,ctypes,shutil,traceback,functools
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1];sys.path.insert(0,str(REPO));os.chdir(REPO)
LIMITS=[512,2048,4096,8192,16384]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=str)+'\n',encoding='utf-8')
def read(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
PAGING=None
def paging_sample():
 global PAGING
 try:
  from ctypes import wintypes
  pdh=ctypes.windll.pdh
  pdh.PdhOpenQueryW.argtypes=[ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
  pdh.PdhAddEnglishCounterW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
  pdh.PdhCollectQueryData.argtypes=[ctypes.c_void_p]
  class Value(ctypes.Structure):_fields_=[('status',wintypes.DWORD),('value',ctypes.c_double)]
  pdh.PdhGetFormattedCounterValue.argtypes=[ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p,ctypes.POINTER(Value)]
  if PAGING is None:
   query=ctypes.c_void_p();assert pdh.PdhOpenQueryW(None,0,ctypes.byref(query))==0;counter=ctypes.c_void_p();assert pdh.PdhAddEnglishCounterW(query,r'\Memory\Pages Input/sec',0,ctypes.byref(counter))==0;PAGING=(query,counter);pdh.PdhCollectQueryData(query);return None
  query,counter=PAGING;pdh.PdhCollectQueryData(query);v=Value();code=pdh.PdhGetFormattedCounterValue(counter,0x200,None,ctypes.byref(v));return v.value if code==0 and v.status in (0,1) else None
 except Exception:return None

def resources():
 import psutil
 class M(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','extended']]
 m=M();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
 g=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();used,total,util=map(float,g.split(','))
 sw=psutil.swap_memory()
 return {'time':time.time(),'gpu_used_mib':used,'gpu_total_mib':total,'gpu_util_pct':util,'ram_available_bytes':m.avail_phys,'ram_total_bytes':m.total_phys,'commit_used_bytes':m.total_page-m.avail_page,'commit_limit_bytes':m.total_page,'pagefile_used_bytes':sw.used,'page_in':sw.sin,'page_out':sw.sout,'disk_free_bytes':shutil.disk_usage(REPO).free,'pages_input_per_sec':paging_sample()}
def safe(r):return r['ram_available_bytes']>=4*1024**3 and r['gpu_total_mib']-r['gpu_used_mib']>=1536 and r['disk_free_bytes']>=4*1024**3 and r['commit_used_bytes']<=.9*r['commit_limit_bytes']

def prepare():
 import yaml
 pins=json.loads((REPO/'experiments/EXP-20261108-006-instruction-readiness/config/pins.json').read_text())
 actual={n:sha(Path(pins['local_snapshot'])/n) for n in pins['files']};assert actual==pins['files']
 assert {n:sha(Path(pins['tokenizer_path'])/n) for n in pins['tokenizer_hashes']}==pins['tokenizer_hashes']
 cfg=json.loads((REPO/'experiments/EXP-20261108-007-instruction-pair-v2/config/control.json').read_text())
 protected={str(p.relative_to(REPO)):sha(p) for name in ['EXP-20261108-010-instruction-v2-train','EXP-20261108-007-instruction-pair-v2','EXP-20261109-001-long-context-feasibility','EXP-20261110-001-long-context-feasibility','EXP-20261110-002-long-context-feasibility','EXP-20261110-003-tokenization-contract','EXP-20261110-004-canonical-long-context-feasibility','EXP-20261110-005-blackwell-attention'] for p in (REPO/'experiments'/name).rglob('*') if p.is_file()}
 dump(ROOT/'raw/protected.json',protected);dump(ROOT/'config/pins.json',pins)
 pre=resources();dump(ROOT/'raw/preflight.json',pre);assert safe(pre) and pre['ram_available_bytes']>=16*1024**3,'resources insufficient: require 16 GiB available at initial preflight'
 from transformers import AutoTokenizer
 from host_finetune.llama_chat_format import training_text_from_row
 from host_finetune.sft_chunk_utils import instruction_for
 tok=AutoTokenizer.from_pretrained(pins['tokenizer_path'],local_files_only=True);tok.model_max_length=10**9
 owners=read(REPO/'experiments/EXP-20261108-007-instruction-pair-v2/raw/control_splits.jsonl')[1:]
 mapping={}
 for o in owners:mapping.setdefault(o['source_line'],set()).add((o['split'],o['group_id']))
 docs=[]
 for i,r in enumerate(read(REPO/'data/cleaned/jasonlemkin_blog.jsonl'),1):
  body=r.get('content','').strip()
  if len(body.split())<50:continue
  title=str(r.get('title') or '').strip()[:500];inst=instruction_for('blog',title)
  row={'instruction':inst,'input':'','output':body,'source':'blog','source_file':'jasonlemkin_blog.jsonl','source_line':i,'sft_role':'unchanged'}
  n=len(tok(training_text_from_row(tok,inst,'',body),add_special_tokens=False)['input_ids'])
  assignment=mapping.get(i,set());split,group=next(iter(assignment)) if len(assignment)==1 else ('unassigned',None)
  docs.append({'row':row,'tokens':n,'split':split,'group_id':group,'body_sha256':hashlib.sha256(body.encode()).hexdigest()})
 dump(ROOT/'config/document_inventory.json',[{k:v for k,v in d.items() if k!='row'}|{'source_line':d['row']['source_line']} for d in docs])
 longest=max(docs,key=lambda d:d['tokens']);dump(ROOT/'config/longest_written.json',longest)
 selections={}
 for limit in LIMITS:
  selected=[]
  for split in ['train','validation']:
   candidates=sorted([d for d in docs if d['split']==split and d['tokens']<=limit-2],key=lambda d:d['tokens'],reverse=True)
   assert candidates
   selected.append(candidates[0])
  if limit==16384 and longest['split']=='train':selected[0]=longest
  stage=ROOT/'config'/str(limit);stage.mkdir()
  expanded=[selected[0]]*16+[selected[1]];rows=[d['row'] for d in expanded];dataset=stage/'dataset.jsonl';dataset.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
  assignments=[{'record_type':'meta','dataset_sha256':sha(dataset),'n_rows':17}]+[{'row_index':i,'split':d['split'],'group_id':d['group_id']} for i,d in enumerate(expanded)]
  splitfile=stage/'splits.jsonl';splitfile.write_text(''.join(json.dumps(r)+'\n' for r in assignments))
  env=dict(cfg['environment']);env.update(FINETUNE_DATASET=str(dataset),SPLIT_MANIFEST=str(splitfile),ADAPTER_DIR=str(ROOT/'stages'/str(limit)/'adapter'),MAX_SEQ_LENGTH=str(limit),MAX_STEPS='3',SAVE_STEPS='3',EVAL_STEPS='3',SAVE_TOTAL_LIMIT='1',FINETUNE_TRAIN_HEAD_N='',LOAD_BEST_MODEL_AT_END='0',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',LOG_VRAM_USAGE='1')
  dump(stage/'environment.json',env);selections[str(limit)]=[{k:v for k,v in d.items() if k!='row'}|{'source_line':d['row']['source_line']} for d in selected]
 dump(ROOT/'config/selections.json',selections)
 (ROOT/'config/packages.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
 manifest={'experiment_id':ROOT.name,'timestamp':datetime.now(timezone.utc).isoformat(),'status':'prepared','git':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'dirty':True},'execution_commands':[f'{sys.executable} -B {__file__} prepare',f'{sys.executable} -B {__file__} run'],'data':{'source_manifest':'config/document_inventory.json','source_hashes':{'clean_blog':sha(REPO/'data/cleaned/jasonlemkin_blog.jsonl'),'raw_blog':sha(REPO/'data/jasonlemkin_blog.jsonl'),'runner':sha(__file__)},'processed_dataset_hash':{str(n):sha(ROOT/'config'/str(n)/'dataset.jsonl') for n in LIMITS},'split_manifest_hash':{str(n):sha(ROOT/'config'/str(n)/'splits.jsonl') for n in LIMITS},'gold_eval_hash':sha(REPO/'data/openai_ft/lemkin_gold_eval.jsonl')},'rag':{k:'n/a: no retrieval' for k in ['persona_profile_hash','chroma_collection','index_version_or_snapshot','embedding_model']},'model':{'model_name':pins['model_repo'],'model_or_adapter_hash':pins['files'],'config':'config/*/environment.json; fresh rank16 adapters, NF4 double quant BF16 adamw_8bit, batch1 accum16, unsloth checkpointing, assistant loss; 3 steps per stage','random_seed':42},'evaluation':{'evaluator_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'judge_model':'n/a: loss only','judge_config':'n/a'},'environment':{'python_version':sys.version,'package_snapshot':'config/packages.txt','hardware':pre},'outputs':{'raw':['raw/','stages/'],'metrics':['metrics/'],'warnings_and_failures':['Blog bylines unverified; inherited eligible train family is not authorship certification.','No synthetic stress case planned; 16K refers to capacity, actual document length recorded.','If absolute longest is not assigned train it will not be trained; record limitation.']}}
 (ROOT/'manifest.yaml').write_text(yaml.safe_dump(manifest,sort_keys=False),encoding='utf-8');(ROOT/'notes.md').write_text('Bounded authorized feasibility; unchanged fixed stack; stop on first failure. Three updates per stage; no full fine-tune. Source train/validation assignments preserved.\n',encoding='utf-8')
 print(json.dumps({'preflight':pre,'selections':selections,'longest':{'tokens':longest['tokens'],'split':longest['split'],'line':longest['row']['source_line']}}),flush=True)

def worker(limit):
 profiling=os.environ.get('FEASIBILITY_PROFILE')=='1'
 expected_steps=3
 tag=f'{limit}_profile' if profiling else str(limit)
 assert os.environ.get('PYTHONUTF8')=='1' and os.environ.get('PYTHONIOENCODING')=='utf-8' and sys.stdout.encoding.lower()=='utf-8'
 dump(ROOT/'raw'/f'{tag}_encoding.json',{'stdout':sys.stdout.encoding,'stderr':sys.stderr.encoding,'utf8_mode':sys.flags.utf8_mode})
 env=json.loads((ROOT/'config'/str(limit)/'environment.json').read_text())
 if profiling:env.update(ADAPTER_DIR=str(ROOT/'profiling'/str(limit)/'attempt1'/'adapter'),MAX_STEPS='3',SAVE_STEPS='3',EVAL_STEPS='3')
 os.environ.update(env)
 dump(ROOT/'raw'/f'{tag}_{"profile" if profiling else "memory"}_environment.json',env)
 pre=resources();assert safe(pre) and pre['ram_available_bytes']>=16*1024**3,'worker startup resource gate'
 pins=json.loads((ROOT/'config/pins.json').read_text())
 assert {n:sha(Path(pins['local_snapshot'])/n) for n in pins['files']}==pins['files']
 assert {n:sha(Path(pins['tokenizer_path'])/n) for n in pins['tokenizer_hashes']}==pins['tokenizer_hashes']
 from host_finetune import finetune as ft
 from checkpoint_policy import configure_args,flags,restore_training
 lifecycle=[]
 def snapshot(phase,model):
  lifecycle.append({'phase':phase,'flags':flags(model),'training':model.training})
  dump(ROOT/'raw'/f'{tag}_lifecycle.json',lifecycle)
 for method in ['from_pretrained','get_peft_model']:
  original_method=getattr(ft.FastLanguageModel,method)
  def traced(*a,_method=method,_original=original_method,**kw):
   answer=_original(*a,**kw);snapshot(_method,answer[0] if isinstance(answer,tuple) else answer);return answer
  setattr(ft.FastLanguageModel,method,traced)
 from serialization_contract import install_policy,round_trip,verify_saved_args
 OriginalConfig=install_policy(ft)
 original_mask=ft.train_on_responses_only
 def traced_mask(trainer,*a,**kw):
  snapshot('before response-only setup',trainer.model)
  answer=original_mask(trainer,*a,**kw)
  snapshot('after response-only setup',answer.model)
  return answer
 ft.train_on_responses_only=traced_mask
 import importlib.util
 candidate_path=REPO/'experiments/EXP-20261110-005-blackwell-attention/config/candidate.py'
 candidate_spec=importlib.util.spec_from_file_location('verified_candidate',candidate_path);candidate=importlib.util.module_from_spec(candidate_spec);candidate_spec.loader.exec_module(candidate)
 from integration import tokenize_dataset,verify_batch
 from host_finetune import tokenization_contract as contract
 import torch
 from transformers import TrainerCallback,AutoTokenizer
 from host_finetune.best_metric_checkpoints import BestMetricCheckpointCallback
 dest=Path(env['ADAPTER_DIR']);result={'limit':limit,'status':'FAIL','gradients':[],'steps':[],'microstep_losses':[]};captured=[]
 class Check(TrainerCallback):
  def on_step_begin(self,args,state,control,**kw):
   torch.cuda.synchronize();self.start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
  def on_pre_optimizer_step(self,args,state,control,model=None,**kw):
   grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None];finite=bool(grads) and all(torch.isfinite(g).all().item() for g in grads);nonzero=any(g.abs().max().item()>0 for g in grads);result['gradients'].append({'step':state.global_step,'finite':finite,'nonzero':nonzero});assert finite and nonzero
  def on_step_end(self,args,state,control,**kw):
   torch.cuda.synchronize();elapsed=time.perf_counter()-self.start;result['steps'].append({'step':state.global_step,'seconds':elapsed,'allocated_peak':torch.cuda.max_memory_allocated(),'reserved_peak':torch.cuda.max_memory_reserved(),'cold_warmup_step':state.global_step==1});dump(ROOT/'metrics'/f'{tag}_progress.json',result)
 Original=ft.SFTTrainer
 class Capture(Original):
  def __init__(self,*a,**kw):
   round_trip(kw['args'],ROOT/'raw'/f'{tag}_worker_training_args.bin',OriginalConfig)
   self.expected_records={}
   for name in ['train_dataset','eval_dataset']:
    kw[name]=tokenize_dataset(kw[name],kw['processing_class'],limit)
   for raw in [read(env['FINETUNE_DATASET'])[0],read(env['FINETUNE_DATASET'])[-1]]:
    expected=contract.prepare_fixture(kw['processing_class'],raw,limit,'canonical-chat.v1');contract.validate(expected,kw['processing_class']);self.expected_records[tuple(expected['reference_ids'])]=expected
   self.device_checks={};self.profiled=False;self.layer_events={}
   snapshot("before trainer init",kw["model"]);super().__init__(*a,**kw);snapshot("after trainer init before restoration",self.model);restore_training(self.model);snapshot("after trainer init restored",self.model);self.add_callback(Check());captured.append(self)
   for ds in [self.train_dataset,self.eval_dataset]:
    for row in ds:
     ids=row['input_ids'];assert len(ids)<=limit
     raw=read(env['FINETUNE_DATASET'])[0 if ds is self.train_dataset else -1];expected=self.processing_class(ft.training_text_from_row(self.processing_class,raw['instruction'],raw['input'],raw['output']),add_special_tokens=False)['input_ids'];assert ids==expected,'unexpected truncation or tokenization change'
   result['checkpoint_flags']={n:bool(m.gradient_checkpointing) for n,m in self.model.named_modules() if hasattr(m,'gradient_checkpointing')}
   for n,m in self.model.named_modules():
    if n.endswith('.layers.0') or n.endswith('.layers.31'):
     self.layer_events[n]=[]
     def hook(module,args,name=n):self.layer_events[name].append({'grad_enabled':torch.is_grad_enabled(),'training':module.training})
     m.register_forward_pre_hook(hook)
   self.probe=next(p for n,p in self.model.named_parameters() if p.requires_grad and 'lora_B' in n);self.before=self.probe.detach().cpu().clone()
  def _prepare_inputs(self,inputs):
   assert torch.backends.cuda.cudnn_sdp_enabled() and not any([torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()]),'cuDNN-only contract violated'
   batch=super()._prepare_inputs(inputs)
   if 'input_ids' in batch:
    ids=tuple(batch['input_ids'][0].detach().cpu().tolist());expected=self.expected_records.get(ids)
    assert expected is not None,'unexpected actual device input IDs'
    name='train' if len(ids)==len(next(iter(self.expected_records))) else 'validation'
    fingerprint=verify_batch(batch,expected,self.processing_class,ROOT/'raw'/f'{tag}_{name}_device_batch.json')
    self.device_checks[name]=fingerprint;result['device_checks']=self.device_checks
   return batch
  def training_step(self,*a,**kw):
   snapshot('immediately before forward',self.model)
   assert flags(self.model) and all(flags(self.model).values())
   counts={n:len(v) for n,v in self.layer_events.items()}
   if profiling and not self.profiled:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
     loss=super().training_step(*a,**kw)
    self.profiled=True
    names=sorted({event.name for event in prof.events()});result['profiled_operators']=names;dump(ROOT/'raw'/f'{tag}_profile_operators.json',names)
    attention=[n for n in names if any(k in n.lower() for k in ['attention','fmha','flash','cutlass','efficient'])];result['attention_operators']=attention
    assert any('_scaled_dot_product_cudnn_attention' in n for n in names) and any('_cudnn_attention_backward' in n for n in names),'fused cuDNN forward/backward missing'
    assert not any('_attention_math' in n for n in names),'math fallback observed'
   else:loss=super().training_step(*a,**kw)
   assert self.layer_events,'no layer recomputation observers attached'
   for name,events in self.layer_events.items():
    current=events[counts[name]:]
    assert [e['grad_enabled'] for e in current]==[False,True],'missing or duplicate backward recomputation in '+name
   result['backward_recomputation_verified']=True
   snapshot('after backward',self.model)
   result['layer_forward_events']=self.layer_events
   assert torch.isfinite(loss).all().item();result['microstep_losses'].append(float(loss.detach().cpu()));return loss
 ft.SFTTrainer=Capture
 # Inspect actual labels after train_on_responses_only has replaced the collator.
 original_train=Capture.train
 def checked_train(self,*a,**kw):
  snapshot('final trainer before restoration',self.model)
  restore_training(self.model)
  snapshot('final trainer restored',self.model)
  import transformers.modeling_utils as modeling_utils
  from unsloth_zoo.gradient_checkpointing import unsloth_checkpoint
  assert modeling_utils.checkpoint is unsloth_checkpoint,'installed smart checkpoint function changed'
  result['mask_checks']=[]
  import unsloth.models.llama as llama
  result['attention_selection']={'varlen':llama.select_attention_backend(True),'dense':llama.select_attention_backend(False),'FA2':bool(llama.HAS_FLASH_ATTENTION),'xformers':bool(llama.HAS_XFORMERS),'note':'Runtime dispatcher selection; no kernel profiler modification.'}
  result['padding_free']={'args':bool(self.args.padding_free),'collator':bool(getattr(self.data_collator,'padding_free',False)),'packing':bool(self.args.packing)}
  assert not self.args.packing
  for ds in [self.train_dataset,self.eval_dataset]:
   for row in ds:
    batch=self.data_collator([row]);
    if getattr(self.data_collator,'padding_free',False):
     assert batch['position_ids'][0].tolist()==list(range(len(row['input_ids']))),'position ids incorrect'
     assert batch['packed_seq_lengths'].tolist()==[len(row['input_ids'])],'sequence boundary metadata incorrect'
     assert 'attention_mask' not in batch
    ids=batch['input_ids'][0].tolist();labels=batch['labels'][0].tolist();assert ids==row['input_ids'],'collator changed token order';active=[i for i,l in enumerate(labels) if l!=-100];assert active and active[0]>0;assert all(labels[i]==ids[i] for i in active);eot=self.processing_class.convert_tokens_to_ids('<|eot_id|>');assert sum(ids[i]==eot for i in active)==1;assert labels[-1]==eot or ids[-1]!=eot
    # Assistant prefix boundary determined from the actual header tokens.
    header=self.processing_class.encode(ft.unsloth_response_markers(self.processing_class)[1],add_special_tokens=False)
    starts=[i+len(header) for i in range(len(ids)-len(header)+1) if ids[i:i+len(header)]==header];assert len(starts)==1;assert all(l==-100 for l in labels[:starts[0]]);assert all(l!=-100 for l in labels[starts[0]:]);result['mask_checks'].append({'tokens':len(ids),'supervised':len(active),'eot_supervised':1})
  return original_train(self,*a,**kw)
 Capture.train=checked_train
 backend_flags=lambda:{'flash':torch.backends.cuda.flash_sdp_enabled(),'efficient':torch.backends.cuda.mem_efficient_sdp_enabled(),'math':torch.backends.cuda.math_sdp_enabled(),'cudnn':torch.backends.cuda.cudnn_sdp_enabled()}
 result['backend_flags_before']=backend_flags();ctx=candidate.native_cudnn_attention();ctx.__enter__();result['backend_flags_active']=backend_flags();assert result['backend_flags_active']=={'flash':False,'efficient':False,'math':False,'cudnn':True}
 try:
  ft.main();trainer=captured[0];assert trainer.state.global_step==expected_steps;result['parameter_changed']=not torch.equal(trainer.before,trainer.probe.detach().cpu());assert result['parameter_changed']
  result['saved_args_verified']=verify_saved_args(trainer.args,dest/'checkpoint-3/training_args.bin',OriginalConfig)['status']
  for cb in list(trainer.callback_handler.callbacks):
   if isinstance(cb,BestMetricCheckpointCallback):trainer.remove_callback(cb)
  assert len(result['microstep_losses'])==16*expected_steps,'expected 16 accumulated microsteps per update'
  before=trainer.evaluate()['eval_loss'];assert math.isfinite(before)
  trainer.model.load_adapter(str(dest),adapter_name='feasibility_reload',is_trainable=False);trainer.model.set_adapter('feasibility_reload');after=trainer.evaluate()['eval_loss'];assert math.isfinite(after) and abs(before-after)<1e-4
  assert AutoTokenizer.from_pretrained(dest,local_files_only=True).get_vocab()==trainer.processing_class.get_vocab()
  result.update(status='PASS',validation_loss=before,reloaded_validation_loss=after,optimizer_steps=expected_steps,adapter_sha256=sha(dest/'adapter_model.safetensors'),history=trainer.state.log_history,optimizer_state_devices=sorted({str(v.device) for state in trainer.optimizer.state.values() for v in state.values() if hasattr(v,'device')}))
  from unsloth_zoo import gradient_checkpointing as gc
  result['activation_offloading']={'cpu_buffers':len(getattr(gc,'CPU_BUFFERS',[])),'cpu_buffer_bytes':sum(x.numel()*x.element_size() for x in getattr(gc,'CPU_BUFFERS',[])),'note':'Runtime pinned CPU buffers are evidence of offload allocation, not a transfer-volume measurement.'}
  result['peak_allocated_after_validation_reload']=torch.cuda.max_memory_allocated();result['peak_reserved_after_validation_reload']=torch.cuda.max_memory_reserved()
  for step in result['steps']:step['processed_tokens_per_second']=result['mask_checks'][0]['tokens']*16/step['seconds'];step['supervised_tokens_per_second']=result['mask_checks'][0]['supervised']*16/step['seconds']
 except Exception as exc:result.update(error=repr(exc),traceback=traceback.format_exc());raise
 finally:
  ctx.__exit__(None,None,None);result['backend_flags_after']=backend_flags();result['backend_flags_restored']=result['backend_flags_after']==result['backend_flags_before'];assert result['backend_flags_restored']
  result['profiled_run']=profiling
  result['peak_allocated_final']=torch.cuda.max_memory_allocated();result['peak_reserved_final']=torch.cuda.max_memory_reserved()
  dump(ROOT/'metrics'/f'{limit}{"_profile" if profiling else ""}.json',result)

def run():
 outcomes={}
 for limit,profile_stage in [(512,False),(512,True),(2048,False),(4096,False),(8192,False),(16384,False)]:
  label=f'{limit}_profile' if profile_stage else str(limit)
  pre=resources()
  if not safe(pre) or pre['ram_available_bytes']<16*1024**3:outcomes[label]={'status':'INCONCLUSIVE','reason':'preflight resource floor','resources':pre};break
  log=(ROOT/'raw'/f'{label}.log').open('w',encoding='utf-8');proc=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker',str(limit)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8','FEASIBILITY_PROFILE':'1' if profile_stage else '0'});samples=[];reason=None;started=time.monotonic();paging_started=None
  while proc.poll() is None:
   r=resources();samples.append(r)
   if r.get('pages_input_per_sec') is not None and r['pages_input_per_sec']>1000 and r['gpu_util_pct']<10:
    if paging_started is None:paging_started=time.monotonic()
   else:paging_started=None
   if paging_started and time.monotonic()-paging_started>30 and time.monotonic()-started>120:reason='sustained paging with low GPU utilization';proc.terminate();break
   if not safe(r):reason='resource safety floor';proc.terminate();break
   if time.monotonic()-started>1800:reason='30 minute stage bound';proc.terminate();break
   time.sleep(.5)
  proc.wait();log.close();dump(ROOT/'raw'/f'{label}_resources.json',samples)
  path=ROOT/'metrics'/f'{label}.json';result=json.loads(path.read_text()) if path.exists() else {'status':'INCONCLUSIVE'}
  result.update(returncode=proc.returncode,monitor_stop=reason,elapsed_seconds=time.monotonic()-started)
  if reason or proc.returncode:result['status']='FAIL' if reason in ['resource safety floor','sustained paging with low GPU utilization'] or result.get('error') else 'INCONCLUSIVE'
  if samples:result['observed_resources']={'max_gpu_used_mib':max(r['gpu_used_mib'] for r in samples),'min_ram_available_bytes':min(r['ram_available_bytes'] for r in samples),'max_commit_used_bytes':max(r['commit_used_bytes'] for r in samples),'max_pagefile_used_bytes':max(r['pagefile_used_bytes'] for r in samples),'max_pages_input_per_sec':max((r['pages_input_per_sec'] for r in samples if r.get('pages_input_per_sec') is not None),default=None),'min_gpu_headroom_mib':min(r['gpu_total_mib']-r['gpu_used_mib'] for r in samples)}
  dump(path,result);outcomes[label]=result;dump(ROOT/'metrics/summary.json',outcomes);print(label,result['status'],result.get('error') or reason,flush=True)
  if result['status']!='PASS':break
 for n in LIMITS:outcomes.setdefault(str(n),{'status':'INCONCLUSIVE','reason':'not attempted after earlier stop'})
 dump(ROOT/'metrics/summary.json',outcomes)
 protected=json.loads((ROOT/'raw/protected.json').read_text());assert all(sha(p)==h for p,h in protected.items());dump(ROOT/'raw/integrity_after.json',{'all_protected_unchanged':True,'files':len(protected)})
if __name__=='__main__':
 assert os.environ.get('PYTHONUTF8')=='1' and os.environ.get('PYTHONIOENCODING')=='utf-8' and sys.stdout.encoding.lower()=='utf-8','launch with inherited UTF-8 environment'
 dump(ROOT/'raw'/('encoding_'+sys.argv[1]+'.json'),{'stdout':sys.stdout.encoding,'stderr':sys.stderr.encoding,'utf8_mode':sys.flags.utf8_mode})
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='worker':worker(int(sys.argv[2]))
 elif sys.argv[1]=='run':run()
