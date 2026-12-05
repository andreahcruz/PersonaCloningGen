"""Detached continuation from checkpoint 100 through global step 250. Segment-006."""
import gc,importlib.util,json,math,os,shutil,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];BASE=R.parents[1];REPO=BASE.parents[1];sys.path.insert(0,str(REPO))
from resources import POLICY,checkpoint_reserve,dump,launch_disk_ok,resources,sha
from schedule import schedule
from stage import DATA,read
class ExternalStop(BaseException):pass
class AllocationFailure(BaseException):pass
PROTECTED=BASE/'continuations/segment-003/adapter/checkpoint-100'
HISTORY=[2.880375862121582,2.777651786804199]
BEST=2.777651786804199
INHERITED_TOKENS=1222904
def frozen():
    for p,h in json.loads((R/'config/frozen.json').read_text()).items():assert sha(REPO/p)==h,('changed frozen file',p)
def beat(step):
    dump(R/'raw/progress_heartbeat.json',{'time':time.time(),'global_step':step,'pid':os.getpid()})
def stop_requested():return (R/'raw/STOP').exists()
def directory_size(path):
    return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())
def main():
    report={'status':'FAIL','steps':[],'logs':[],'evaluations':[{'step':50,'loss':HISTORY[0],'inherited':True},{'step':100,'loss':HISTORY[1],'inherited':True}],'checkpoints':[],'batches':[],'denominators':[],'optimizer_steps':100,'inherited_examples':1600,'inherited_supervised_tokens':INHERITED_TOKENS,'resume_checks':{},'best_checkpoint':{'step':100,'loss':BEST,'path':str(BASE/'continuations/segment-003/best_checkpoint'),'inherited':True,'adapter_sha256':'51ab5dd393d113001fdc8541eecf33adf18d0bdd804fd815bf4c1d1528008979'},'replayed_unsaved_steps':'Steps 101-126 from segment-003 and steps 101-125 from segment-004 and segment-005 were not checkpointed. This run trains them again from checkpoint 100.'}
    try:train(report)
    except ExternalStop:report['status']='STOPPED';report.setdefault('stop_reason','external_shutdown')
    except AllocationFailure:report['status']='FAILED';report.setdefault('stop_reason','allocation_failure')
    except BaseException as exc:report['error']=repr(exc);report['traceback']=traceback.format_exc();report['status']='FAIL'
    finally:
        dump(R/'metrics/training.json',report)
        cleanup()
        if report['status'] in ('FAIL','FAILED'):raise SystemExit(1)
def cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except Exception:pass
def train(report):
    frozen();os.environ.update(json.loads((R/'config/environment.json').read_text()))
    pins=json.loads((DATA/'config/pins.json').read_text())
    for root,field in [('local_snapshot','files'),('tokenizer_path','tokenizer_hashes')]:
        for p,h in pins[field].items():assert sha(Path(pins[root])/p)==h
    resources();host=resources();dump(R/'raw/worker_preflight.json',host);beat(100)
    checkpoint_bytes=directory_size(PROTECTED)
    assert launch_disk_ok(host['disk_free_bytes'],checkpoint_bytes),('checkpoint disk reserve',host['disk_free_bytes'],checkpoint_bytes)
    assert PROTECTED.is_dir()
    diagnosis=BASE/'diagnoses/adapter-002/config/adapter_diagnosis.py'
    spec=importlib.util.spec_from_file_location('verified_adapter_diagnosis',diagnosis);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    align_destination_dtype=mod.align_destination_dtype
    from host_finetune import finetune as ft
    import torch
    from transformers import TrainerCallback
    from torch.utils.data import SequentialSampler
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from serialization_contract import install_policy,round_trip,verify_saved_args
    from checkpoint_save import assert_adapter_configs_equivalent,quarantine_checkpoint,reject_identity_change,retain_verified,save_without_mutating_args
    from checkpoint_policy import restore_training,flags
    from integration import tokenize_dataset
    from pilot_contract import canonical,verify
    from resume_contract import equal,load_rng,capture_rng,restore_rng,normalize_rng,resume_offset
    checkpoint=PROTECTED
    saved_rng=load_rng(checkpoint/'rng_state.pth')
    saved_scheduler=torch.load(checkpoint/'scheduler.pt',map_location='cpu',weights_only=True)
    saved_trainer=json.loads((checkpoint/'trainer_state.json').read_text())
    custom=json.loads((checkpoint/'continuation_state.json').read_text())
    assert saved_trainer['global_step']==100 and saved_trainer['max_steps']==250 and saved_trainer['save_steps']==50
    assert custom['cursor']==1600 and custom['validation_history']==HISTORY and custom['best_loss']==BEST
    original_class=install_policy(ft);filter_original=ft._filter_sft_config_kwargs
    def configure(kwargs):
        out=filter_original(kwargs);out.update(logging_steps=1,max_steps=250,num_train_epochs=1,save_steps=25,eval_steps=50,save_total_limit=3)
        assert out['gradient_checkpointing'] and out['bf16'] and not out['fp16'] and out['save_steps']==25 and out['eval_steps']==50
        return out
    ft._filter_sft_config_kwargs=configure
    loader=ft.FastLanguageModel.from_pretrained
    def checked_loader(*a,**kw):
        q=kw.get('quantization_config');assert q is not None,'refuse quantization fallback'
        assert q.bnb_4bit_quant_type=='nf4' and q.bnb_4bit_use_double_quant and q.bnb_4bit_compute_dtype==torch.bfloat16
        return loader(*a,**kw)
    ft.FastLanguageModel.from_pretrained=checked_loader
    class NoExtraBest(TrainerCallback):
        def __init__(self,*a,**kw):self.paths={};self.best={}
    ft.BestMetricCheckpointCallback=NoExtraBest
    rows=read(BASE/'config/execution_dataset.jsonl');trainrows=rows[:4000];valrows=rows[4000:];captured=[]
    class Metrics(TrainerCallback):
        def on_train_begin(self,args,state,control,**kw):
            assert state.global_step==100 and state.save_steps==50 and state.eval_steps==50
            state.save_steps=25;state.eval_steps=50;args.save_steps=25;args.eval_steps=50
            saves,evals=schedule(state.save_steps,state.eval_steps)
            assert saves==[125,150,175,200,225,250] and evals==[150,200,250]
            report['schedule_correction']={'restored_save_steps':50,'effective_save_steps':state.save_steps,'effective_eval_steps':state.eval_steps,'recovery_checkpoints':saves,'validation_steps':evals}
            dump(R/'raw/schedule_correction.json',report['schedule_correction']);beat(100)
        def on_step_begin(self,args,state,control,**kw):
            torch.cuda.synchronize();self.start=time.perf_counter();torch.cuda.reset_peak_memory_stats();captured[0].step_tokens=0;beat(state.global_step)
        def on_pre_optimizer_step(self,args,state,control,model=None,**kw):
            assert 100<=state.global_step<250,'refuse an optimizer step outside 101..250'
            if state.global_step==100:
                trainer=captured[0]
                assert trainer.cursor==1616 and len(report['batches'])==16 and state.save_steps==25
                required=['adapter','optimizer','scheduler','rng','trainer_progress','sampler_start','custom_history','first_forward_rng','masking','cuDNN','recomputation','token_normalization','schedule']
                assert all(report['resume_checks'].get(k) is True for k in required),report['resume_checks']
                report['resume_checks']['next_optimizer_step']=101
                dump(R/'raw/pre_step101_verification.json',report['resume_checks'])
            gs=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert gs and all(torch.isfinite(g).all().item() for g in gs),'nonfinite gradients'
            assert any(g.abs().max().item()>0 for g in gs),'zero gradients'
            report['last_gradient']={'step':state.global_step+1,'finite':True,'post_clip_norm':math.sqrt(sum(float(g.float().pow(2).sum()) for g in gs))}
        def on_step_end(self,args,state,control,**kw):
            torch.cuda.synchronize();elapsed=time.perf_counter()-self.start;trainer=captured[0]
            report['optimizer_steps']=state.global_step;beat(state.global_step)
            if state.global_step>=250:control.should_training_stop=True
            if stop_requested():
                report['external_stop']=True;report['stop_reason']='external_shutdown';control.should_training_stop=True
                if host_can_save():control.should_save=True
                else:report['external_save']='skipped: checkpoint disk reserve'
            latest=next((x for x in reversed(report['logs']) if 'loss' in x),{})
            learning_rate=latest.get('learning_rate')
            if learning_rate is None and getattr(trainer,'lr_scheduler',None) is not None:
                learning_rate=trainer.lr_scheduler.get_last_lr()[0]
            step_record={'step':state.global_step,'seconds':elapsed,'supervised_tokens':trainer.step_tokens,'tokens_per_second':trainer.step_tokens/elapsed if elapsed else None,'loss':latest.get('loss'),'learning_rate':learning_rate,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'gpu_used_mib':resources().get('gpu_used_mib'),**report.get('last_gradient',{})}
            report['steps'].append(step_record)
            dump(R/'metrics/progress.json',{'status':'RUNNING','global_step':state.global_step,'target_global_step':250,'cursor':trainer.cursor,'steps_completed':len(report['steps']),'last':step_record,'last_loss':latest.get('loss'),'learning_rate':learning_rate,'evaluations':report['evaluations'],'checkpoints':[x['step'] for x in report['checkpoints']]})
        def on_log(self,args,state,control,logs=None,**kw):
            for k in ['loss','grad_norm','learning_rate']:
                if k in (logs or {}):assert math.isfinite(logs[k]),('nonfinite log',k)
            report['logs'].append({'step':state.global_step,**(logs or {})})
        def on_evaluate(self,args,state,control,metrics=None,**kw):
            loss=metrics['eval_loss'];assert math.isfinite(loss)
            trainer=captured[0]
            if trainer.reload_check:return
            report['evaluations'].append({'step':state.global_step,'loss':loss})
            if state.global_step>8 and loss>trainer.postwarm_losses[-1]:trainer.increases+=1
            elif state.global_step>8:trainer.increases=0
            if state.global_step>8:trainer.postwarm_losses.append(loss)
    Original=ft.SFTTrainer
    class Capture(Original):
        def __init__(self,*a,**kw):
            self.expected_train=[canonical(kw['processing_class'],r) for r in trainrows]
            self.expected_val={tuple(c['input_ids']):c for c in [canonical(kw['processing_class'],r) for r in valrows]}
            for name in ['train_dataset','eval_dataset']:kw[name]=tokenize_dataset(kw[name],kw['processing_class'],16384)
            round_trip(kw['args'],R/'raw/training_args.bin',original_class)
            super().__init__(*a,**kw);restore_training(self.model)
            self.cursor=resume_offset(100,16,1);self.in_training_step=False;self.step_tokens=0;self.reload_check=False;self.increases=custom['consecutive_increases'];self.postwarm_losses=list(HISTORY);self.best_loss=BEST;self.events={};self.window_tokens=None
            self.resume_first_forward=False;self.parameter_ids={}
            for name,m in self.model.named_modules():
                if name.endswith('.layers.0') or name.endswith('.layers.31'):
                    self.events[name]=[]
                    def hook(module,args,n=name):
                        if self.in_training_step:self.events[n].append(torch.is_grad_enabled())
                    m.register_forward_pre_hook(hook)
            assert len(self.events)==2
            self.probe=next(p for n,p in self.model.named_parameters() if p.requires_grad and 'lora_B' in n);self.before=self.probe.detach().cpu().clone()
            captured.append(self);self.add_callback(Metrics())
        def _get_train_sampler(self,*a,**kw):return SequentialSampler(self.train_dataset)
        def _load_optimizer_and_scheduler(self,*a,**kw):
            result=super()._load_optimizer_and_scheduler(*a,**kw)
            expected=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True)
            assert equal(expected,self.optimizer.state_dict()),'optimizer restore differs'
            params={n:p for n,p in self.model.named_parameters() if p.requires_grad}
            grouped=[p for g in self.optimizer.param_groups for p in g['params']]
            assert len(grouped)==len(params) and {id(p) for p in grouped}=={id(p) for p in params.values()}
            assert all(id(p)==self.parameter_ids[n] for n,p in params.items())
            assert all(int(self.optimizer.state[p]['step'])==100 for p in grouped)
            report['resume_checks']['optimizer']=True;del expected
            assert equal(saved_scheduler,self.lr_scheduler.state_dict()),'scheduler restore differs'
            assert self.args.max_steps==250 and self.args.get_warmup_steps(250)==8
            assert abs(self.optimizer.param_groups[0]['lr']-saved_scheduler['_last_lr'][0])<1e-15
            report['resume_checks']['scheduler']=True
            assert self.accelerator.scaler is None,'unexpected scaler in BF16 run'
            report['resume_checks']['scaler']='not applicable: BF16, scaler is None'
            return result
        def _load_rng_state(self,*a,**kw):
            result=super()._load_rng_state(*a,**kw)
            assert equal(normalize_rng(saved_rng),capture_rng()),'RNG restore differs'
            report['resume_checks']['rng']=True
            return result
        def verify_resume(self):
            assert self.state.global_step==100 and abs(self.state.epoch-.4)<1e-9
            assert self.state.save_steps==25 and self.state.eval_steps==50
            report['resume_checks']['trainer_progress']=True;report['resume_checks']['schedule']=True
            assert self.cursor==1600 and self.args.ignore_data_skip is False
            assert self.best_loss==BEST and self.postwarm_losses==HISTORY
            report['resume_checks']['custom_history']=True
            saved=load_file(str(checkpoint/'adapter_model.safetensors'),device='cpu')
            live=get_peft_model_state_dict(self.model)
            assert len(saved)==448 and equal(saved,live),'adapter restore differs'
            params=dict(self.model.named_parameters())
            for name in saved:
                parameter_name=name.replace('.lora_A.weight','.lora_A.default.weight').replace('.lora_B.weight','.lora_B.default.weight')
                assert id(params[parameter_name])==self.parameter_ids[parameter_name]
            report['resume_checks']['adapter']=True;del saved,live
            assert equal(normalize_rng(saved_rng),capture_rng()),'RNG changed after restore'
            report['resume_checks']['first_forward_rng']=True
            self.before=self.probe.detach().cpu().clone()
        def get_batch_samples(self,*a,**kw):
            batches,denom=super().get_batch_samples(*a,**kw)
            if batches:
                expected=sum(int((b['labels'][...,1:]!=-100).sum()) for b in batches)
                assert denom is not None and int(denom)==expected,('accumulation denominator',denom,expected)
                self.window_tokens=expected;report['denominators'].append({'cursor':self.cursor,'microbatches':len(batches),'supervised_tokens':expected,'actual':int(denom)})
                if self.cursor==1600:
                    assert len(batches)==16
                    for i,b in enumerate(batches):verify(b,self.expected_train[1600+i])
                    report['resume_checks']['sampler_start']=True
            return batches,denom
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None,**kw):
            if self.in_training_step:
                assert num_items_in_batch is not None and int(num_items_in_batch)==self.window_tokens,'loss normalization changed'
                report['resume_checks']['token_normalization']=True
            return super().compute_loss(model,inputs,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch,**kw)
        def _prepare_inputs(self,inputs):
            assert torch.backends.cuda.cudnn_sdp_enabled() and not any([torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()])
            batch=super()._prepare_inputs(inputs)
            if 'input_ids' in batch:
                if self.in_training_step:expected=self.expected_train[self.cursor]
                else:
                    n=int(batch['attention_mask'][0].sum());expected=self.expected_val[tuple(batch['input_ids'][0,:n].detach().cpu().tolist())]
                fp=verify(batch,expected)
                if self.in_training_step:
                    report['resume_checks']['masking']=True;report['resume_checks']['cuDNN']=True
                    row=trainrows[self.cursor];fp.update(task=row['task'],source=row['source'],group_id=row['group_id'],source_document_id=row['source_document_id'],visit=self.cursor)
                    self.cursor+=1;self.step_tokens+=expected['supervised'];report['batches'].append(fp)
            return batch
        def training_step(self,*a,**kw):
            if stop_requested() and not self.resume_first_forward:raise ExternalStop()
            if stop_requested() and self.resume_first_forward:
                report['external_stop']=True;report['stop_reason']='external_shutdown'
                if host_can_save():self._save_checkpoint()
                raise ExternalStop()
            if not self.resume_first_forward:
                self.verify_resume();self.resume_first_forward=True
            assert flags(self.model) and all(flags(self.model).values())
            counts={n:len(v) for n,v in self.events.items()};self.in_training_step=True
            try:loss=super().training_step(*a,**kw)
            except torch.cuda.OutOfMemoryError as exc:
                report['stop_reason']='cuda_oom';dump(R/'raw/allocation_failure.json',{'error':repr(exc)});raise AllocationFailure(exc)
            except RuntimeError as exc:
                if 'out of memory' in str(exc).lower():
                    report['stop_reason']='cuda_oom';dump(R/'raw/allocation_failure.json',{'error':repr(exc)});raise AllocationFailure(exc)
                raise
            finally:self.in_training_step=False
            assert torch.isfinite(loss).all().item(),'nonfinite loss'
            for n,v in self.events.items():assert v[counts[n]:]==[False,True],('recomputation lost',n)
            report['resume_checks']['recomputation']=True
            return loss
        def _save_checkpoint(self,*a,**kw):
            rng_before=capture_rng();self.checkpoint_rng_before=rng_before
            try:return self._verified_save(*a,**kw)
            finally:
                restore_rng(rng_before);assert equal(rng_before,capture_rng())
        def _verified_save(self,*a,**kw):
            assert self.state.global_step not in (50,100)
            assert host_can_save(),'disk cannot hold a complete checkpoint'
            assert self.args.save_total_limit==3
            def write():
                return super(Capture,self)._save_checkpoint(*a,**kw)
            save_without_mutating_args(self.args,write,persistent_limit=3)
            path=(R/'adapter'/f'checkpoint-{self.state.global_step}').resolve()
            assert path.is_relative_to((R/'adapter').resolve()) and path!=PROTECTED.resolve()
            try:entry=verify_checkpoint(self,path)
            except Exception as exc:
                quarantine_checkpoint(path,R,exc)
                raise
            retain_verified(R/'adapter',limit=3,protected=(PROTECTED,))
            assert PROTECTED.is_dir() and sha(PROTECTED/'adapter_model.safetensors')=='51ab5dd393d113001fdc8541eecf33adf18d0bdd804fd815bf4c1d1528008979'
            report['checkpoints'].append(entry)
        def evaluate(self,*a,**kw):
            return super().evaluate(*a,**kw)
    def host_can_save():
        return resources()['disk_free_bytes']>=checkpoint_reserve(directory_size(PROTECTED))
    def verify_checkpoint(trainer,path):
        import torch
        required=['adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','training_args.bin']
        assert all((path/n).is_file() and (path/n).stat().st_size for n in required)
        verify_saved_args(trainer.args,path/'training_args.bin',original_class)
        assert_adapter_configs_equivalent(json.loads((PROTECTED/'adapter_config.json').read_text(encoding='utf-8')),json.loads((path/'adapter_config.json').read_text(encoding='utf-8')))
        reject_identity_change({'learning_rate':0.0001,'scheduler_horizon':250,'sampler_cursor':1600+(trainer.state.global_step-100)*16,'gradient_accumulation_steps':16,'eval_steps':50,'save_steps':25,'bf16':True,'fp16':False,'loss_normalization':'assistant_token_weighted','dataset_sha256':'ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922'},{'learning_rate':trainer.args.learning_rate,'scheduler_horizon':trainer.args.max_steps,'sampler_cursor':trainer.cursor,'gradient_accumulation_steps':trainer.args.gradient_accumulation_steps,'eval_steps':trainer.args.eval_steps,'save_steps':trainer.args.save_steps,'bf16':bool(trainer.args.bf16),'fp16':bool(trainer.args.fp16),'loss_normalization':'assistant_token_weighted','dataset_sha256':'ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922'})
        opt=torch.load(path/'optimizer.pt',map_location='cpu',weights_only=True);assert opt['state'] and opt['param_groups'];del opt
        scheduler=torch.load(path/'scheduler.pt',map_location='cpu',weights_only=True);assert scheduler['last_epoch']==trainer.state.global_step;del scheduler
        saved=load_file(str(path/'adapter_model.safetensors'),device='cpu');live=get_peft_model_state_dict(trainer.model)
        assert len(saved)==448 and set(saved)==set(live) and all(torch.equal(v,live[k].detach().cpu()) for k,v in saved.items())
        assert equal(normalize_rng(load_rng(path/'rng_state.pth')),trainer.checkpoint_rng_before),'saved RNG differs from optimizer boundary'
        entry={'step':trainer.state.global_step,'adapter_sha256':sha(path/'adapter_model.safetensors'),'path':str(path.relative_to(R)),'status':'PASS','verified':True}
        current=next((x for x in reversed(report['evaluations']) if x['step']==trainer.state.global_step),None)
        if trainer.state.global_step%50==0 and current is not None:
            trainer.reload_check=True
            try:reload_loss=trainer.evaluate()['eval_loss']
            finally:trainer.reload_check=False;restore_training(trainer.model)
            assert abs(reload_loss-current['loss'])<1e-4,('reload loss mismatch',current['loss'],reload_loss)
            entry.update(loss=current['loss'],reloaded_loss=reload_loss)
            if current['loss']<trainer.best_loss:
                temporary=R/'best_pending';best=R/'best_checkpoint'
                if temporary.exists():shutil.rmtree(temporary)
                shutil.copytree(path,temporary)
                assert sha(temporary/'adapter_model.safetensors')==entry['adapter_sha256']
                if best.exists():shutil.rmtree(best)
                temporary.rename(best);trainer.best_loss=current['loss'];report['best_checkpoint']=entry|{'path':'best_checkpoint'}
        state={'global_step':trainer.state.global_step,'cursor':trainer.cursor,'best_loss':trainer.best_loss,'validation_history':trainer.postwarm_losses,'consecutive_increases':trainer.increases,'cumulative_examples':trainer.cursor,'inherited_examples':1600,'segment_examples':len(report['batches']),'cumulative_supervised_tokens':INHERITED_TOKENS+sum(x['supervised_tokens'] for x in report['batches']),'sampling_sha256':sha(DATA/'config/proposed_exposure_plan.jsonl'),'scheduler_horizon':250,'recoverable_optimizer_boundary':True}
        dump(path/'continuation_state.json',state)
        del saved,live
        return entry
    ft.SFTTrainer=Capture
    original_train=Capture.train
    def checked_train(self,*a,**kw):
        restore_training(self.model)
        import transformers.modeling_utils as mu
        from unsloth_zoo.gradient_checkpointing import unsloth_checkpoint
        assert mu.checkpoint is unsloth_checkpoint
        for ds,expected in [(self.train_dataset,self.expected_train),(self.eval_dataset,list(self.expected_val.values()))]:
            for i,row in enumerate(ds):verify(self.data_collator([row]),expected[i])
        assert kw.get('resume_from_checkpoint')==str(checkpoint),kw
        self.parameter_ids={n:id(p) for n,p in self.model.named_parameters() if p.requires_grad}
        original_load=self.model.load_adapter
        def load_verified(model_id,adapter_name='default',is_trainable=False,*args,**kwargs):
            kwargs['autocast_adapter_dtype']=False
            saved=load_file(str(Path(model_id)/'adapter_model.safetensors'),device='cpu')
            changed=align_destination_dtype(self.model,saved)
            result=original_load(model_id,adapter_name,is_trainable=is_trainable,*args,**kwargs)
            assert len(saved)==448 and equal(saved,get_peft_model_state_dict(self.model)),'exact restored adapter mismatch'
            report['destination_dtype_alignment_count']=len(changed)
            return result
        self.model.load_adapter=load_verified
        return original_train(self,*a,**kw)
    Capture.train=checked_train
    candidate=REPO/'experiments/EXP-20261110-005-blackwell-attention/config/candidate.py'
    spec=importlib.util.spec_from_file_location('cudnn_candidate',candidate);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    started=time.time()
    with mod.native_cudnn_attention():
        ft.main();t=captured[0]
        assert t.state.global_step<=250 and PROTECTED.is_dir()
        if not (report.get('external_stop') or report.get('stop_reason')):
            assert t.state.global_step==250 and t.cursor==4000 and len(report['steps'])==150
        if report['steps']:assert not torch.equal(t.before,t.probe.detach().cpu()),'adapter did not update'
        final=R/'adapter'/f"checkpoint-{t.state.global_step}/adapter_model.safetensors"
        new_tokens=sum(x['supervised_tokens'] for x in report['steps'])
        seconds=sum(x['seconds'] for x in report['steps'])
        outcome='PASS' if t.state.global_step==250 and not report.get('stop_reason') else 'STOPPED'
        report.update(status=outcome,optimizer_steps=t.state.global_step,segment_optimizer_steps=t.state.global_step-100,actual_examples=t.cursor-1600,cumulative_examples=t.cursor,new_supervised_tokens=new_tokens,cumulative_supervised_tokens=INHERITED_TOKENS+new_tokens,duration_seconds=time.time()-started,train_seconds=seconds,tokens_per_second=(new_tokens/seconds if seconds else None),peak_allocated=max(x['peak_allocated'] for x in report['steps']),peak_reserved=max(x['peak_reserved'] for x in report['steps']),final_adapter_sha256=sha(final) if final.is_file() else None,final_checkpoint=str(final.parent.relative_to(R)) if final.is_file() else None)
if __name__=='__main__':main()
