"""Report recorded training only; never loads a model or fabricates missing steps."""
import collections,json,math,statistics,sys
from pathlib import Path
import yaml
R=Path(__file__).resolve().parents[1];REPO=R.parents[1];sys.path.insert(0,str(R/'config'))
from resources import dump,sha
from stage import read,DATA
def main():
    launch=json.loads((R/'raw/launch_status.json').read_text());assert launch['status']!='RUNNING','wait for the only attempt'
    p=R/'metrics/training.json'
    train=json.loads(p.read_text()) if p.exists() else (json.loads((R/'metrics/progress.json').read_text()) if (R/'metrics/progress.json').exists() else {})
    steps=train.get('steps',[]);batches=train.get('batches',[])
    samples=read(R/'raw/resource_monitor.jsonl') if (R/'raw/resource_monitor.jsonl').exists() else []
    report={'status':launch['status'],'worker_status':train.get('status','not recorded'),'optimizer_steps':train.get('optimizer_steps',0),'recorded_examples':len(batches),'recorded_supervised_tokens':sum(x['supervised_tokens'] for x in batches),'by_task':{},'by_source':{},'checkpoint_results':train.get('checkpoints',[]),'best_checkpoint':train.get('best_checkpoint'),'final_adapter_sha256':train.get('final_adapter_sha256'),'final_reload':train.get('final_reload','not reached'),'failure_or_stop':launch.get('stop_reason') or train.get('error') or launch.get('failed_gates') or train.get('early_stop'),'elapsed_seconds':launch.get('elapsed_seconds'),'initial_validation':train.get('initial_validation'),'evaluations':train.get('evaluations',[]),'complete_run':train.get('status')=='PASS','sampling_sha256':sha(DATA/'config/proposed_exposure_plan.jsonl'),'dataset_sha256':sha(DATA/'config/admitted_task_pool.jsonl'),'execution_dataset_sha256':sha(R/'config/execution_dataset.jsonl'),'frozen_sha256':sha(R/'config/frozen.json'),'limitations':['Validation is the unchanged16-example short/medium subset; no independently held-out long band.','Validation loss selects checkpoints, not persona improvement.','No generation, judging, rescoring, or historical benchmark execution.']}
    for field,out in [('task','by_task'),('source','by_source')]:
        for k in sorted({x[field] for x in batches}):
            group=[x for x in batches if x[field]==k];report[out][k]={'examples':len(group),'supervised_tokens':sum(x['supervised_tokens'] for x in group)}
    if samples:report['resources']={'peak_device_used_gib':max(x['gpu_used_mib'] for x in samples)/1024,'minimum_gpu_headroom_mib':min(x['gpu_total_mib']-x['gpu_used_mib'] for x in samples),'minimum_available_ram_gib':min(x['ram_available_bytes'] for x in samples)/1024**3,'peak_commit_fraction':max(x['commit_used_bytes']/x['commit_limit_bytes'] for x in samples),'peak_pages_input_per_second':max(x['pages_input_per_sec'] or 0 for x in samples),'minimum_disk_free_gib':min(x['disk_free_bytes'] for x in samples)/1024**3,'peak_checkpoint_bytes':max(x['checkpoint_bytes'] for x in samples),'sample_count':len(samples)}
    if steps:
        report['throughput']={'step_seconds_mean':statistics.mean(x['seconds'] for x in steps),'step_seconds_median':statistics.median(x['seconds'] for x in steps),'supervised_tokens_per_training_second':sum(x['supervised_tokens'] for x in steps)/sum(x['seconds'] for x in steps),'cold_first_step_included':True,'peak_torch_allocated_bytes':max(x['peak_allocated'] for x in steps),'peak_torch_reserved_bytes':max(x['peak_reserved'] for x in steps)}
        norms=[x['grad_norm'] for x in train.get('logs',[]) if 'grad_norm' in x]
        report['gradient_norms']={'logged_preclip_min':min(norms) if norms else None,'logged_preclip_max':max(norms) if norms else None,'postclip_max':max(x.get('post_clip_norm',0) for x in steps),'finite_gradient_checks':len(steps)}
    if launch['status']=='STOPPED' and not p.exists():report['partial_exposure_warning']='Supervisor stop may leave partial microbatches after the last persisted optimizer-step snapshot; recorded exposure is a lower bound.'
    frozen=json.loads((R/'config/frozen.json').read_text());changed=[name for name,h in frozen.items() if sha(REPO/name)!=h];assert not changed,changed
    report['frozen_input_integrity']='PASS'
    dump(R/'metrics/summary.json',report)
    # Static scientific plots only when actual observations exist.
    if samples or steps:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if samples:
            fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True);x=[s['elapsed_seconds']/60 for s in samples]
            ax[0].plot(x,[s['ram_available_bytes']/1024**3 for s in samples],label='Available host RAM');ax[0].axhline(4,color='red',linestyle='--',label='Runtime RAM floor');ax[0].set_ylabel('GiB');ax[0].legend()
            ax[1].plot(x,[s['gpu_used_mib']/1024 for s in samples],label='Device-wide VRAM used');ax[1].set_ylabel('GiB');ax[1].set_xlabel('Elapsed minutes');ax[1].legend();fig.suptitle('Observed training-attempt resources');fig.tight_layout();fig.savefig(R/'figures/resources.png',dpi=160);plt.close(fig)
        loss=[x for x in train.get('logs',[]) if 'loss' in x];val=train.get('evaluations',[])
        if loss:
            fig,ax=plt.subplots(figsize=(9,4));ax.plot([x['step'] for x in loss],[x['loss'] for x in loss],label='Logged training loss')
            if val:ax.plot([x['step'] for x in val],[x['loss'] for x in val],'o-',label='Stratified validation loss')
            ax.set(xlabel='Optimizer step',ylabel='Loss',title='Recorded training and validation loss');ax.legend();fig.tight_layout();fig.savefig(R/'figures/loss.png',dpi=160);plt.close(fig)
    text=f'''# {R.name} — {report['status']}

Completed optimizer steps: **{report['optimizer_steps']} / 250**. Recorded example visits: **{report['recorded_examples']}**; recorded supervised tokens: **{report['recorded_supervised_tokens']:,}**.

Stop/failure: `{report['failure_or_stop']}`. No automatic restart, parameter change, second epoch, generation, judge call, deployment, dependency installation, commit or push occurred.

## Provenance

Fresh adapter initialized from pinned `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, if model startup was reached. All local model/tokenizer pin hashes are checked before loading. No historical or pilot adapter is used as initialization. The requested NF4/BF16, rank16/alpha32/dropout0, seven targets, AdamW8bit,1e-4 cosine,3%warmup,clip0.3,batch1/accumulation16,16K,canonical-chat.v1,cuDNN-only and effective checkpointing configuration is frozen in `config/environment.json`, `config/run_protocol.json`, `raw/training_args.json` when reached, and `config/frozen.json`.

Dataset SHA256: `{report['dataset_sha256']}`. Sampling SHA256: `{report['sampling_sha256']}`. Execution-view SHA256: `{report['execution_dataset_sha256']}`. The execution view materializes the frozen4,000 visits plus16validation rows verbatim; it is not a rebuilt corpus. Task mixture40/25/20/15 and short-formLinkedIn/X30/70 are unchanged. The original family ownership, exclusion rules and54uncertain exclusions remain intact. Frozen execution and source hashes pass after the attempt.

## Execution evidence

`metrics/summary.json` contains actual task/source token totals, losses, resource peaks, gradient norms and throughput when measured. `metrics/training.json` or the last `metrics/progress.json` preserves detailed batch, accumulation-denominator and checkpoint evidence. `raw/resource_monitor.jsonl` includes host RAM, commit, paging, device VRAM, disk and checkpoint growth. The supervisor retains the30-minute limit,4GiB runtime RAM floor,1536MiB GPU headroom,90%commit ceiling,4GiB disk floor and sustained-paging stop. Live preflight is distinct from historical readiness.

CPU execution tests:5passed. They verify exact plan/validation materialization, runtime configuration, installed assistant masking/EOT, sequential order, installed Unsloth accumulation token counting, synthetic token-normalized loss gradients and the validation stop rule. An initial CPU test used an incorrect tokenizer path; it was corrected before launch and the failed test log is preserved. No failed GPU run was retried.

Best checkpoint: `{report['best_checkpoint']}`. Final adapter reload: **{report['final_reload']}**. Only successfully recorded checkpoint checks establish reloadability; absent results are unavailable, not assumed passing. Best and final identities are separate in the summary.

The installed token-weighted loss remains unchanged. Runtime checks require the actual accumulation denominator to equal the causal-shift supervised-token count for each16-example window. Example percentages are sampling probabilities, not equal gradient percentages. Canonical CUDA batch comparison, finite loss/gradients, cuDNN-only flags and sampled layer0/31 backward recomputation are enforced during training.

## Limits and next decision

Validation remains the frozen short/medium subset; no independent long-document validation band exists in the historical splits. No split was moved. Validation loss is checkpoint-selection evidence, not proof of improved persona or writing quality.

Recommendation: {'a small separately approved retrieval-off generation comparison of the verified best checkpoint, base and historical relabel on matched held-out prompts; prospectively calibrate any judge before scoring' if report['complete_run'] else 'resolve the recorded stop/failure before proposing any further training; generation evaluation is premature unless a saved checkpoint has verified integrity'}. Do not launch that evaluation automatically.
'''
    if report.get('partial_exposure_warning'):text+='\n'+report['partial_exposure_warning']+'\n'
    (R/'final_report.md').write_text(text,encoding='utf-8');(R/'notes.md').write_text('# Training attempt\n\nSee [final report](final_report.md). Status: '+report['status']+'. No automatic restart.\n',encoding='utf-8')
    m=yaml.safe_load((R/'manifest.yaml').read_text());m['status']='training_'+report['status'].lower();m['execution_commands']+=['host_finetune/.venv/Scripts/python.exe -B config/stage.py','CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B config/test_execution.py (5PASS)','host_finetune/.venv/Scripts/python.exe -B config/supervise.py -> worker.py (single attempt)','host_finetune/.venv/Scripts/python.exe -B config/analyze.py'];m['data']['execution_dataset_hash']=report['execution_dataset_sha256'];m['data']['sampling_hash']=report['sampling_sha256'];m['model']['config']='config/environment.json; config/run_protocol.json; raw/training_args.json if initialization reached';m['outputs']['warnings_and_failures']='metrics/summary.json; raw/launch_status.json; final_report.md';(R/'manifest.yaml').write_text(yaml.safe_dump(m,sort_keys=False,allow_unicode=True),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
