"""Isolated one-pass pilot; supervisor owns resource stop/timeout controls."""
import hashlib,json,math,os,sys,time
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path.insert(0,str(REPO))
def read(p):
    with Path(p).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,default=str)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def frozen():
    for p,h in json.loads((R/'config/frozen.json').read_text()).items():assert sha(R/p)==h,('frozen input changed',p)
def setup():
    from resources import resources,safe
    pre=resources();assert safe(pre) and pre['ram_available_bytes']>=16*1024**3,'pre-start gate'
    frozen();env=json.loads((R/'config/environment.json').read_text());os.environ.update(env)
    pins=json.loads((R/'config/pins.json').read_text())
    for root,hashes in [('local_snapshot','files'),('tokenizer_path','tokenizer_hashes')]:
        for p,h in pins[hashes].items():assert sha(Path(pins[root])/p)==h
    from host_finetune import finetune as ft
    from serialization_contract import install_policy
    original_class=install_policy(ft)
    filt=ft._filter_sft_config_kwargs
    def configure(kwargs):
        out=filt(kwargs);out.update(logging_steps=1,num_train_epochs=1,max_steps=24)
        return out
    ft._filter_sft_config_kwargs=configure
    # Reject the production helper's fallback attempt if explicit NF4 fails.
    loader=ft.FastLanguageModel.from_pretrained
    def checked_loader(*a,**kw):
        q=kw.get('quantization_config');assert q is not None,'refuse implicit quantization fallback'
        assert q.bnb_4bit_quant_type=='nf4' and q.bnb_4bit_use_double_quant
        return loader(*a,**kw)
    ft.FastLanguageModel.from_pretrained=checked_loader
    return ft,original_class

def train():
    ft,original_class=setup()
    import torch
    import importlib.util
    from transformers import TrainerCallback,AutoTokenizer
    from serialization_contract import round_trip,verify_saved_args
    from checkpoint_policy import flags,restore_training
    from integration import tokenize_dataset
    from pilot_contract import canonical,verify
    from host_finetune.best_metric_checkpoints import BestMetricCheckpointCallback
    candidate=REPO/'experiments/EXP-20261110-005-blackwell-attention/config/candidate.py'
    spec=importlib.util.spec_from_file_location('cudnn_candidate',candidate);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows=read(R/'config/dataset.jsonl');owners=read(R/'config/splits.jsonl')[1:]
    train_ids={r['document_id'] for r,o in zip(rows,owners) if o['split']=='train'}
    assert len(train_ids)==384
    report={'status':'FAIL','steps':[],'gradients':[],'logs':[],'evaluations':[],'batches':[]};captured=[]
    class Metrics(TrainerCallback):
        def on_step_begin(self,args,state,control,**kw):
            torch.cuda.synchronize();self.started=time.perf_counter();torch.cuda.reset_peak_memory_stats();captured[0].step_supervised=0
        def on_pre_optimizer_step(self,args,state,control,model=None,**kw):
            grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            ok=bool(grads) and all(torch.isfinite(g).all().item() for g in grads)
            nonzero=any(g.abs().max().item()>0 for g in grads);assert ok and nonzero
            report['gradients'].append({'step':state.global_step,'finite':ok,'nonzero':nonzero})
        def on_step_end(self,args,state,control,**kw):
            torch.cuda.synchronize();elapsed=time.perf_counter()-self.started;n=captured[0].step_supervised
            report['steps'].append({'step':state.global_step,'seconds':elapsed,'supervised_tokens':n,'supervised_tokens_per_second':n/elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'cold':state.global_step==1});dump(R/'metrics/training_progress.json',report)
        def on_log(self,args,state,control,logs=None,**kw):report['logs'].append({'step':state.global_step,**(logs or {})})
        def on_evaluate(self,args,state,control,metrics=None,**kw):
            assert math.isfinite(metrics['eval_loss'])
            report['evaluations'].append({'step':state.global_step,**metrics,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()})
    Original=ft.SFTTrainer
    class Capture(Original):
        def __init__(self,*a,**kw):
            round_trip(kw['args'],R/'raw/worker_training_args.bin',original_class)
            self.expected={tuple(c['input_ids']):c for c in (canonical(kw['processing_class'],r) for r in rows)}
            for n in ['train_dataset','eval_dataset']:kw[n]=tokenize_dataset(kw[n],kw['processing_class'],16384)
            super().__init__(*a,**kw);restore_training(self.model)
            self.seen=Counter();self.events={};self.in_training_step=False;self.step_supervised=0
            for name,module in self.model.named_modules():
                if name.endswith('.layers.0') or name.endswith('.layers.31'):
                    self.events[name]=[]
                    def hook(m,args,n=name):self.events[n].append({'grad':torch.is_grad_enabled(),'training':m.training})
                    module.register_forward_pre_hook(hook)
            assert len(self.events)==2
            self.probe=next(p for n,p in self.model.named_parameters() if p.requires_grad and 'lora_B' in n);self.before=self.probe.detach().cpu().clone()
            captured.append(self);self.add_callback(Metrics())
        def _prepare_inputs(self,inputs):
            assert torch.backends.cuda.cudnn_sdp_enabled() and not any([torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()])
            batch=super()._prepare_inputs(inputs)
            if 'input_ids' in batch:
                mask=batch.get('attention_mask');n=int(mask[0].sum()) if mask is not None else batch['input_ids'].shape[1]
                ids=tuple(batch['input_ids'][0,:n].detach().cpu().tolist());expected=self.expected[ids]
                fp=verify(batch,expected);fp['training']=self.in_training_step
                report['batches'].append(fp)
                if self.in_training_step:
                    assert expected['id'] in train_ids
                    self.seen[expected['id']]+=1;self.step_supervised+=expected['supervised']
            return batch
        def training_step(self,*a,**kw):
            assert flags(self.model) and all(flags(self.model).values())
            counts={n:len(v) for n,v in self.events.items()};self.in_training_step=True
            try:loss=super().training_step(*a,**kw)
            finally:self.in_training_step=False
            for n,events in self.events.items():assert [e['grad'] for e in events[counts[n]:]]==[False,True]
            assert torch.isfinite(loss).all().item()
            return loss
    ft.SFTTrainer=Capture
    original_train=Capture.train
    def checked_train(self,*a,**kw):
        restore_training(self.model)
        import transformers.modeling_utils as mu
        from unsloth_zoo.gradient_checkpointing import unsloth_checkpoint
        assert mu.checkpoint is unsloth_checkpoint
        for ds in [self.train_dataset,self.eval_dataset]:
            for row in ds:verify(self.data_collator([row]),self.expected[tuple(row['input_ids'])])
        report['initial_validation']=self.evaluate()['eval_loss'];assert math.isfinite(report['initial_validation'])
        restore_training(self.model)
        return original_train(self,*a,**kw)
    Capture.train=checked_train
    before_flags=[torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled(),torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.cudnn_sdp_enabled()]
    try:
        with mod.native_cudnn_attention():
            ft.main();trainer=captured[0];assert trainer.state.global_step==24
            assert set(trainer.seen)==train_ids and set(trainer.seen.values())=={1},'unexpected cycling or omissions'
            report['parameter_changed']=not torch.equal(trainer.before,trainer.probe.detach().cpu());assert report['parameter_changed']
            report['saved_args']=verify_saved_args(trainer.args,R/'adapter/checkpoint-24/training_args.bin',original_class)['status']
            for cb in list(trainer.callback_handler.callbacks):
                if isinstance(cb,BestMetricCheckpointCallback):trainer.remove_callback(cb)
            loss=trainer.evaluate()['eval_loss']
            trainer.model.load_adapter(str(R/'adapter'),adapter_name='pilot_reload',is_trainable=False);trainer.model.set_adapter('pilot_reload')
            reload_loss=trainer.evaluate()['eval_loss'];assert math.isfinite(loss) and abs(loss-reload_loss)<1e-4
            assert AutoTokenizer.from_pretrained(R/'adapter',local_files_only=True).get_vocab()==trainer.processing_class.get_vocab()
            report.update(status='PASS',optimizer_steps=24,distinct_training_documents=384,exposure_counts=dict(trainer.seen),validation_loss=loss,reloaded_validation_loss=reload_loss,recomputation_verified=True,layer_events=trainer.events,adapter_sha256=sha(R/'adapter/adapter_model.safetensors'),history=trainer.state.log_history)
    except Exception as exc:
        report['error']=repr(exc);raise
    finally:
        report['backend_flags_restored']=before_flags==[torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled(),torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.cudnn_sdp_enabled()]
        dump(R/'metrics/training.json',report)
if __name__=='__main__':train()
