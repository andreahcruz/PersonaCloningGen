import yaml
"""Finalize a stopped preflight; never converts planned exposure into results."""
import csv,json,platform,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'config'))
from prepare import read,dump,sha,REPO

def main():
    assert not (R/'config/evidence_freeze.json').exists(), 'preserve frozen report evidence'
    prep=json.loads((R/'metrics/preparation.json').read_text());w=json.loads((R/'metrics/weighting.json').read_text());g=json.loads((R/'metrics/gates.json').read_text())
    testlog=(R/'raw/cpu_tests.log').read_text();assert 'Ran 11 tests' in testlog and '\nOK\n' in testlog
    for x in g['gates']:
        if x['id'] in [3,6,9]:x['status']='PASS_CPU';x['evidence']+='; 11 focused CPU tests pass, including source-span equality, deterministic replay and installed preparation/masking/collation on 12 representative rows. CUDA unattempted.'
    dump(R/'metrics/gates.json',g)
    docs=read(R/'config/documents.jsonl');rows=read(R/'config/task_pool.jsonl')
    with (R/'metrics/ownership.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['split','candidate_documents','families','blog','linkedin','x','body_tokens','prepared_chat_tokens'])
        for split,v in prep['ownership'].items():writer.writerow([split,v['documents'],v['families'],*[v['sources'].get(s,0) for s in ['blog','linkedin','x']],v['target_tokens']['total'],v['chat_tokens']['total']])
    with (R/'metrics/task_source_exposure.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['pool','available_examples','planned_visits','expected_supervised_tokens','expected_token_share','linear_compute_proxy_share','attention_compute_proxy_share','actual_visits'])
        for t,v in w['expected_by_pool'].items():writer.writerow([t,v['available_examples'],v['planned_examples'],v['expected_supervised_tokens'],v['expected_supervised_tokens_share'],v['expected_linear_compute_proxy_share'],v['expected_attention_compute_proxy_share'],0])
    model={'status':'REFERENCE_ONLY_NOT_EXECUTED','base_initialization':'fresh adapter from pinned base; no historical or pilot adapter initialization','pins':'config/pins.json','quantization':'NF4 double quantization; BF16 compute','lora':{'r':16,'alpha':32,'dropout':0,'targets':['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']},'optimizer':'adamw_8bit','learning_rate':1e-4,'schedule':'cosine','warmup_ratio':.03,'gradient_clip':.3,'microbatch':1,'gradient_accumulation':16,'training_seed':42,'sampling_seed':298,'tokenization':'canonical-chat.v1','max_sequence_tokens':16384,'dynamic_sequences':True,'packing':False,'loss':'assistant only; accumulation normalization requires verification','attention':'fused cuDNN SDPA only; preserve EXP009 guard','checkpointing':'restore supported reentrant checkpointing and observe actual recomputation as in EXP009/010','steps_max':250,'eval_save_interval':50,'recovery_checkpoints':3,'best_validation_checkpoint':'separately preserved','stop':'nonfinite loss/gradient, supervision/backend/checkpoint/resource failure, or two consecutive strictly increasing stratified validation losses at post-warmup evaluations; warmup ceil(250*.03)=8. Baseline is not an increase. No automatic restart.'}
    dump(R/'config/proposed_model.json',model)
    protocol={'status':'NOT_EXECUTABLE_NO_HELD_OUT_SUITE_FROZEN','persona_profile':'october-2026.v1','safety_profile':'october-safety.v1','reference':'docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md','definitions_unchanged':True,'retrieval':'off','arms':['pinned base','historical relabel','new adapter if training passes'],'matched':'identical held-out source prompts, seeds, chat encoding and decoding configuration required; no reuse of unmatched scores','judge':'prospective transport and writing-quality calibration required; failed/missing dimensions remain unavailable','diagnostics':['surface-style distance by medium','separate fixed-length style','six historical writing-quality dimensions if calibrated','perspective/stance','completion/cap/terminal token metadata','word ranges and task adherence','repetition and 12-word train copying','evidence-relative unsupported first-person events where applicable'],'validation':'existing validation owners only; stratified short/medium/long subset not frozen because preparation failed','selection':'validation loss only; not proof of persona improvement','no_scaling':'regression or unavailable calibrated quality cannot support automatic scale recommendation'}
    dump(R/'config/proposed_evaluation.json',protocol)
    validation_lengths=[d['tokens'] for d in docs if d['split']=='validation']
    summary=f'''# EXP-20261111-006 — stopped before training

**Pretraining acceptance FAILED. No adapter was created; zero optimizer steps, zero trained examples and zero supervised training tokens.**

This registered experiment implements and CPU-tests source reconciliation and a candidate multitask preparation. The candidate is rejected, not a final eligible training dataset. The requested GPU run and evaluation remain unexecuted. No model loading, generation, judging, package change, deployment, commit, or prior-artifact overwrite occurred.

## Why execution stopped

1. **Authorship exclusion failure.** Candidate `blog:17`, cleaned source line17, explicitly introduces a collaboration with Harry Stebbings, Jason Lemkin and Rory O'Driscoll. It passed the initial guest/transcript screen. The follow-up review records22 indicator matches across the candidate corpus; these are review flags, not22 proven third-party authorship findings. The explicit collaboration example alone prevents approval of the source-authorship gate. Generic blog byline uncertainty remains a separately disclosed limitation.
2. **Derived-task preparation defect and severe exposure imbalance.** The initial builder recognized only sentence-final double-newline paragraph boundaries. These cleaned blogs predominantly use single newlines. It therefore produced only7 openings and7 continuations. A250-step plan would visit each opening114–115 times and each continuation85–86 times, with one source document appearing203 times across tasks. This is a builder limitation, not evidence that the corpus has only7 valid sentence boundaries. The original mixture has not been changed or trained.
3. **Training startup RAM failed.** Read-only preflight measured9.776GiB available against the established16GiB threshold. Device usage was1937MiB of16303MiB; disk free12.274GiB; commit34.103GiB of75.158GiB. The first sandboxed monitor call could not access a Windows performance counter; the approved outside-sandbox call succeeded. Its initial paging value is null by design and does not verify a sustained monitor. Inference thresholds were not substituted for training thresholds.

See `metrics/gates.json` for all11 gates. Actual accumulation-loss normalization, recovery-storage budgeting, continuous resource monitoring, training checkpoint configuration and GPU checks remain unverified. A frozen validation subset and execution-ready evaluation protocol were not created after failure. Candidate validation chat lengths top out at{max(validation_lengths)} tokens, so coverage of genuinely long documents must be addressed without changing split ownership.

## Reconciled ownership — rejected candidate, not training clearance

The24,235 length denominator is reproduced exactly:3,466 blogs,809 LinkedIn posts and19,960 X posts. The original EXP-20261001-008 source-family ownership is authoritative; retained relabel assignments agree with it. Missing/conflicting ownership is excluded rather than assigned a new split. Transcripts are outside the written-source pool and none enter this candidate.

| Original split | Candidate documents | Families | Blog | LinkedIn | X | Body tokens | Prepared-chat tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    for split,v in prep['ownership'].items():summary+=f"| {split} | {v['documents']:,} | {v['families']:,} | {v['sources']['blog']:,} | {v['sources']['linkedin']:,} | {v['sources']['x']:,} | {v['target_tokens']['total']:,} | {v['chat_tokens']['total']:,} |\n"
    summary+='''
The candidate contains12,063 documents;12,172 length-eligible documents were excluded. These are exhaustive, disjoint dispositions. Actual approved final train/validation/test counts are **unavailable**, because the candidate failed acceptance. Do not cite9,161 as an approved training count.

Primary exclusion reasons (one reason per document; all recorded reasons remain in JSONL):

'''
    for reason,n in prep['exclusions_primary'].items():summary+=f'- {reason}: {n:,}.\n'
    summary+='''
All48 identified non-Jason LinkedIn posts are excluded;47 have authorship as their primary exclusion and the remaining record has an earlier primary reason. Raw sources and historical assignments are unchanged. Every length-eligible record has an ownership ledger entry. Every candidate and derived row retains source file, physical line, body hash, family ID and original split. Derived targets also record exact character spans.

The duplicate screen compares each candidate against all29,749 cleaned written records, including rejected and unassigned records. Normalized exact equality and binary hashed word-trigram cosine>=0.80 reject cross-split or unknown-owner matches;719 candidates were removed directly. Excluded families also quarantine admitted siblings. Same-split duplication can remain and is disclosed by document/family count differences. This operational lexical screen does not prove semantic independence.

Complete targets preserve existing cleaned records byte-for-byte; they do not reconstruct raw scraped page layout. Canonical chat formatting strips surrounding whitespace only; no internal target text is cut. Historical complete-post and partial-task wording is reused. Untitled social prompts use the historical generic topic fallback, avoiding the old target-prefix topic leak. This is an explicit preparation choice, not an instruction-only November variant.

## Proposed exposure, never executed

The example mixture remains40% complete articles,25% complete short posts,20% openings,15% continuations. Within short posts LinkedIn/X remains30/70. At250 steps ×16 examples, this means1,600/1,000/800/600 visits. Source visits are3,000 blog,300 LinkedIn and700 X.

| Pool | Available rows | Planned visits | Expected supervised tokens | Token share | Linear compute proxy share | Attention compute proxy share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    for t,v in w['expected_by_pool'].items():summary+=f"| {t} | {v['available_examples']:,} | {v['planned_examples']:,} | {v['expected_supervised_tokens']:,.1f} | {100*v['expected_supervised_tokens_share']:.2f}% | {100*v['expected_linear_compute_proxy_share']:.2f}% | {100*v['expected_attention_compute_proxy_share']:.2f}% |\n"
    summary+=f'''
Expected unique family coverage is{w['expected_unique_families']:.2f}, assuming independent within-pool shuffles. The seed298 dry plan covers1,780 documents and1,711 families. Seven blog documents recur across all three article-derived tasks; the maximum document exposure is203. Each pool completes a pass before repeating a row. This satisfies within-pool ordering but does not make the extreme source exposure acceptable.

Full articles alone contribute69.75% of expected target tokens; all blog tasks contribute95.59%, despite75% of example visits. These global token shares are exposure summaries, not verified gradient weights. Per-example loss averaging would follow example shares; per-accumulation-window token normalization depends on each window's token count. The actual trainer path was not exercised. Installed loss-source behavior alone is insufficient proof of correct accumulation normalization.

Linear chat-token totals and squared-length attention totals are **compute proxies**, not measured GPU time, memory or speed. Length-aware execution batching is not implemented in the rejected plan. Microbatch1 already has no inter-example padding; any future length reordering must preserve selected identities, probabilities and no-repeat-before-pass ordering.

## Tests and retained evidence

11 focused CPU tests pass, including original input hashes, exhaustive disposition accounting, unchanged ownership and disjoint family splits, complete/derived source-span equality, exclusion of all48 non-Jason posts, deterministic sampling, no premature within-pool repeats, all9,175 task-row canonical checks, and the installed preparation/response-masking/collator on12 length/task representatives. Corrupting EOT labels and forcing undersized capacity are rejected. Tests also reproduce the boundary limitation and confirm that the candidate is refused. Passing those tests does **not** make the failed authorship gate pass.

The input integrity check covers8 source/split/exclusion/gold files. No claim of a before/after hash audit of every historical model or experiment is made. Original artifacts were only read. `config/pins.json` preserves the prior model/tokenizer identities; local tokenizer hashes were verified, while model weights were not loaded or rehashed in this CPU-only preflight.

The initial registration script encountered a Windows path-key mismatch before writing its manifest; that bookkeeping issue was corrected. It did not change dataset artifacts or trigger model execution. The first resource-counter failure and the successful outside-sandbox check are separately recorded.

## Unavailable requested results

Training curves, validation-loss trajectory, gradient norms, recomputation, VRAM peaks during training, tokens/sec, checkpoint integrity, generation completion/cap behavior, writing quality, persona diagnostics and matched base/relabel comparisons are **not measured** in this experiment. No values are invented or imported from historical experiments. No live judge calibration was attempted. The restored October metric definitions remain unchanged.

`config/proposed_model.json` records the requested stack and stop/checkpoint policy; `config/proposed_evaluation.json` records the unchanged October evaluation requirements. They are reference specifications, not an executable or approved run freeze. `config/evidence_freeze.json` hashes the rejected candidate and evidence for preservation only.

## Recommendation

**Stop; repair preparation before training.** The smallest correction is to recognize sentence-final single-newline boundaries and strengthen explicit collaboration/third-party attribution exclusions, then rebuild in a fresh experiment and re-audit exposure with the same provisional weights. Do not reduce article weight merely to compensate for this defective derived pool. Resolve long-validation coverage using existing owners, verify actual loss normalization, budget three recovery checkpoints plus a separate best checkpoint, and qualify the monitor with at least16GiB startup RAM before any later training launch. No automatic resume or additional run was started.
'''
    (R/'final_report.md').write_text(summary,encoding='utf-8')
    (R/'notes.md').write_text('# Stopped preflight\n\nSee [final report](final_report.md). Authorship and derived-pool acceptance fail; training startup RAM below16GiB. Zero model/optimizer/generation/judge execution. Candidate retained as rejected evidence.\n',encoding='utf-8')
    m=yaml.safe_load((R/'manifest.yaml').read_text());m['status']='stopped_preflight_failed_no_training'
    m['data']['processed_dataset_hash']=sha(R/'config/task_pool.jsonl');m['data']['candidate_document_hash']=sha(R/'config/documents.jsonl')
    m['model']['config']='config/proposed_model.json (not executed)';m['model']['random_seed']={'training':42,'sampling':298}
    m['outputs']['warnings_and_failures']='metrics/gates.json; final_report.md; raw/cpu_tests.log'
    m['execution_commands'] += ['host_finetune/.venv/Scripts/python.exe -B config/register.py (initial Windows path key error corrected before manifest creation)','read-only resources.resources(): first sandbox performance-counter error; approved outside-sandbox check succeeds, startup RAM fails','host_finetune/.venv/Scripts/python.exe -B config/audit.py','CUDA_VISIBLE_DEVICES=-1 host_finetune/.venv/Scripts/python.exe -B config/test_preflight.py (11 tests PASS)','host_finetune/.venv/Scripts/python.exe -B config/report.py','python -m project_pm check-manifest '+str((R/'manifest.yaml').relative_to(REPO)),'python -m project_pm check']
    (R/'manifest.yaml').write_text(yaml.safe_dump(m,sort_keys=False,allow_unicode=True),encoding='utf-8')
    # Immutable record of candidate/code identities; this is NOT training clearance.
    freeze={str(p.relative_to(R)).replace('\\','/'):sha(p) for folder in ['config','metrics'] for p in (R/folder).glob('*') if p.is_file() and p.name!='evidence_freeze.json'}
    dump(R/'config/evidence_freeze.json',{'purpose':'rejected candidate preservation; no training authorized by this freeze','files':freeze})
    print('Report completed; training remains stopped.')
if __name__=='__main__':main()
