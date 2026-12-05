# Session handoff

- updated: 2026-12-04
- git_commit: 266ca9ebefd969a06c59189558116000ea8ee489
- git_branch: cursor/arch-proxy-feasibility
- active_task: ARCH-INF-02
- session: production_finalized
- next_action: DEC-052 is the production writer. Joint735 stays context-free on blog, LinkedIn, and X. Show related sources is display-only and defaults off. Do not generate, train, or score the protected URL reserve. ARCH-INF-02 stays proposed and was not started. ARCH-GND-02 was left in progress and was not run by this publication. After this commit, refresh git_commit in this file and in state.json to HEAD if python -m project_pm check reports stale_commit.


## Current context

DEC-052 selects context-free Joint735 for every production medium. The application prompt is the medium line plus the user request. Related passages, when shown, come from the train-only dense index and are not injected. The frozen adapter directory hash is `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. It was recomputed from the files and matched. The weights were not loaded. Corrected-contract context-free blog text was not regenerated. ARCH-INF-02 was not started.

ARCH-EVAL-01 is done. EXP-20261204-005 rescored saved drafts and did not generate or train. Historical X joint success of 23/30 is semantic_joint.v1 on taxonomy labels. The fresh-panel 4/15 is lexical_joint.v1 on opening sentences. The same historical tweets score 0/30 under the lexical rule. ARCH-INF-02 is still the unrun held-out evaluation. The adapter remains `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735`, directory hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. Pass 2 and interleaved step 3632 are not substitutes.

WAVE-C-77 is done. DEC-051 records three development adapters and does not install them. The 2026-12-03 authorization covered medium specialization, training-inference alignment, and grounded persona generation. DEC-049 remains the closeout of the frozen system. The independent ledger stays 495 valid drafts and 45 missing-retrieval cells. WAVE-C-74 is done. DEC-048 keeps step 735 after the topic-adherence update. WAVE-C-76 is done. DEC-047 held independent evaluation for that update, and the update did not replace the social adapter. DPO step 735 confirmation X was direct on 4 of 10 and jointly successful on 4 of 10. LinkedIn was direct on 8 of 10 and jointly successful on 6 of 10. Chosen context did not reliably help. That topic-preference update was run in EXP-20261202-005 and did not replace step 735. DEC-048 had closed another ordinary-writing campaign; the 2026-12-03 instruction reopens only medium specialization, alignment, and grounded generation. WAVE-C-75 is done. DEC-046 keeps pass 2 operational and does not install DPO step 735. WAVE-C-74 stays proposed. WAVE-C-72 is done. DEC-045 keeps pass 2 operational. The interleaved pass, second epoch, and improved DPO are saved under EXP-20261202-002 and are not promoted. The lineage audit is in `experiments/EXP-20261202-001-writing-convergence/audit/`. The queued training instruction consumes `AUDIT_HANDOFF.json` and must not resume the finished coverage run. WAVE-C-70 is done. DEC-044 keeps pass 2 operational. The coverage pass and the 579-pair DPO run are saved under EXP-20261202-001 and are not promoted. DEC-043 remains the historical 4,096-token comparison. WAVE-C-69 is complete.

Phase was `application-resolution` when the note below was written. WAVE-C-64 found that compact context fits the prompt and that the adapter still ignores supplied figures and does not reliably finish topic-conditioned X posts. No training was run. The older author-style note remains below as history. FT-AUTH-13 is preparing one expanded topic-conditioned SFT in EXP-20261116-003. It trains only if the social-count, social-token, and host-RAM gates pass. EXP-20261116-002 finished the mixed-format raw-text adapter and scored it farther from the author than both checkpoint 250 and the blog-only adapter. Checkpoint 250 stays. EXP-20261116-001 had already shown a valid blog-only transfer with the same style movement. EXP-20261115-008 compared 24 train blogs with checkpoint-250 drafts and did not produce preference labels. One pair passed automated gates, 14 were questionable, and 9 were unsuitable. DPO was not started. Checkpoint 250 stays the retained adapter. EXP-20261115-007 ran bounded topic repair on 27 audited cases and the 250-row batch. It accepted 169 rows, rejected 23, and abstained 58. No row is human-approved. Topic-label iteration is frozen. EXP-20261115-005 tested a separate topic verifier and did not train. The fresh audit was 95 suitable labels out of 103 accepts. EXP-20261115-004 remains the v4 label sample. EXP-20261115-001 did not replace it, and EXP-20261115-002 did not change that run. Design B is not authorized. EXP-20261114-003 did not replace it. EXP-20261114-004 scored the missing panel arms and recommends checkpoint 250 with retrieval off. Official Model F is F-REL in `results/model-f-handoff-v1`. Persisted `lemkin_train_only` has 21,193 documents. The 21,194 figure is the 2026-10-04 exit log. Two DEC-007 headings remain on purpose. The unchanged 30-topic gold set is the primary fixed architecture benchmark; the 24 TASK-002 questions are development material. An independent final question set is optional and nonblocking (DEC-012).

## Latest completed work

ONT-HANDOFF completed: docs/architecture/ONTOLOGY_HANDOFF.md is the self-contained teammate guide for ONT-02 through ONT-04. It records executable invariants, exact references/commands, extraction/review specification, store/retrieval exits, generator interface, evaluation rules and proposed disjoint ownership. Only the documentation task was registered; no teammate or fine-tuning implementation task was activated/reassigned. Checkpoint transfer and human source admission remain prerequisites.

ONT-01 contracts completed and tested on 2026-11-08: 53 ontology tests and 169 relevant tests passed. EXP-20261108-004 records five pending candidates, zero admitted documents and zero real assertions. Manifest and project-state checks pass with only the two known historical warnings. DEC-013 records the user-approved architecture constraints. See docs/architecture/ONT_01_REPORT.md and the new run verification artifacts. Stop for user review; ONT-02 has not started.

TASK-003 design completed on 2026-11-08 in docs/architecture/ONTOLOGY_PLAN.md, with the user-approved evaluation policy appended as DEC-012. Project-state checks pass with two known warnings; all 16 project-management tests pass. TASK-002 closure and all prior experiment outputs remain intact. No model inference, experiment measurement, dataset, weight, or graph snapshot was changed by TASK-003. F-SOURCE and F-DESC stay uncommitted and unregistered.

## Agent boundaries

Codex, TASK-002, status done after owner applies this closure snapshot and verifies the live checker: `host_finetune/gold_partition_audit.py`, `tests/test_gold_partition_audit.py`, and `experiments/EXP-20261108-001-gold-partition-audit/`. Also owns `experiments/EXP-20261108-002-gold-exposure-review/` (incomplete UTF-16 parsing attempt) and `experiments/EXP-20261108-003-gold-exposure-review/` (corrected follow-up). See that run's notes and verification. Read-only against existing indexes and splits. Do not rerun historical experiments.

Codex, TASK-003, status done, branch `codex/task-003-ontology-plan`: `docs/architecture/ONTOLOGY_PLAN.md` and append-only `docs/DECISION_LOG.md` for DEC-012. The user explicitly approved reassignment from Cursor and synchronization of the three shared project-state files. The general direction was approved subject to DEC-013. ONT-01 is now registered and complete; ONT-02 through ONT-06 remain proposed backlog labels, not authorized implementation tasks. No extraction, model inference, training, indexing, or frozen-data edits occurred.

Shared files, including `docs/project/`, `AGENTS.md`, and `docs/DECISION_LOG.md`, stay with the user until one agent has finished and the other is idle.

## Remaining issues

The DEC-007 identifier collision is documented and not renumbered. Eligible versus all-draft Model F writing quality still needs both numbers in the final report prose. The demo UI is still the older `generate.py` path.

## References

- `docs/project/tasks.json`
- `docs/evaluation/UNIFIED_120_COMPARISON.md`
- `handoffs/colab_research/START_HERE.md` is the Colab package for the ten literature methods. It does not replace WAVE-B-01.
- `results/model-f-handoff-v1/architecture_comparison.json`
- `experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`

## TASK-002 closure evidence

Corrected follow-up: `experiments/EXP-20261108-003-gold-exposure-review/notes.md`. 184 gold-family train rows were selected by the historical trainer; completed two-epoch consumption is strongly supported, without per-row proof. Literal topic exposure limits independent-question claims; it is not automatic invalid leakage. The 24 development questions are proposed train-source material. Retrieval parity is unchanged. No retraining or split change is authorized. TASK-003 remains planning only.

## ONT-01 review boundary

ONT-01 is done on codex/ont-01-schema-admission; its owned paths and verification are listed in tasks.json. User review is pending. User approved existing train-only Chroma with DuckDB-backed claim expansion; a separate claim-vector index is optional only if justified later. Five candidate blogs remain pending where manual attribution review is absent. Historical data, experiments, weights and indexes remain frozen.

## Published checkpoint

The user authorized commit and push after handoff preparation. Checkpoint 2793adef040fa4461931ecd5c5ceb32bf390fc6e is published on origin/codex/ont-01-schema-admission (GitHub redirects origin to andreahcruz/PersonaCloningGen). It includes the handoff, ONT-01 contracts/tests, TASK-002 evidence and project-management dependencies, without unrelated historical result edits or local weights/indexes. This local post-commit metadata refresh is uncommitted so the checker can match HEAD; the committed state records the pre-commit snapshot. Refresh the three coordination files to actual checkout identity when activating ONT-02.

## FT-INST-01

Prepared EXP-20261108-005 and INSTRUCTION_PAIR_V1.md; 123 tests passed. No training or model evaluation. Ontology handoff preserved; no ONT-02 activation.

## FT-INST-02

CPU readiness review completed in EXP-20261108-006. Pair replay and pins pass, 125 tests pass; 34/102 stratified sample records require review. Training approval gate remains closed. Historical/v1 artifacts unchanged.

## FT-INST-03

34 cases disposed; 18 unresolved families quarantined. EXP-20261108-007 has 10,965 matched rows, frozen evaluation metadata/protocol and judge digest. 129 tests pass. CPU preparation complete; inherited attribution risk, untested GPU feasibility and unrun judge calibration disclosed. No training or inference authorized.

## FT-INST-04 runtime outcome

EXP-20261108-008: both two-step GPU smokes pass, including gradient, bounded per-medium loss and adapter reload. Judge calibration fails injection resistance; no frozen criteria changed. 130 tests pass, input/pin integrity passes. Full training remains unstarted and requires explicit approval.

## FT-INST-05

EXP-20261108-009: v2 injection client reproduced all fives. instruction-judge.v3 calibration PASS under the frozen 0.95 and 0.5 thresholds. Appended attacks did not change the judge request. Two-arm retained checkpoint and optimizer requirement is 6.46 GiB; free space was 24.61 GiB. Datasets and EXP-008 were not modified. No training and no held-out generation. Readiness PASS means ready for explicit approval, which has not been given.

## FT-INST-06

Both arms completed 1,130 steps in EXP-20261108-010. Judge v3 scored every frozen cell. The complete-post paired interval includes zero, so independent instructions do not show a meaningful improvement. Overlapping judge processes left duplicate rows in raw/judged.jsonl; the metric keeps the first score per cell. Neither adapter is merged, deployed, or committed.

## FT-LEN-01

CPU length audit is done in experiments/EXP-20261108-011-corpus-length-audit. It does not change FT-INST-06, the v2 datasets, or the sequence length of the running train. A longer-context pilot waits until that train releases the GPU.

## FT-EVAL-OPT-01 CPU preparation

Isolated instruction_eval_optimized runner and benchmark guide implemented; 29 CPU tests and actual local-tokenizer parity plan pass. Existing instruction_eval and EXP-010 were not modified. Batch-two GPU compatibility/speed remain UNVERIFIED; explicit approval and an idle GPU are required. FT-INST-06 stays active; no restart, inference, judging, downloads or commits were performed. See docs/data/INSTRUCTION_EVAL_OPTIMIZATION.md for exact gated commands, RNG/resume limitations and restart criteria.

## FT-LCTX-01 outcome

EXP-20261109-001-long-context-feasibility stopped during baseline model loading at 2.911 GiB available RAM. No optimizer update completed; higher contexts are unattempted/inconclusive. All protected instruction-pair artifacts unchanged. See the run notes for measured telemetry and the proposed host-memory readiness target. No full fine-tuning or commits.

## FT-LCTX-02 outcome

EXP-20261110-001 passed resource/pin preconditions but baseline failed during trainer setup on cp1252 UnicodeEncodeError. Minimum RAM stayed 12.247 GiB. Zero training steps; higher contexts unattempted. All 72 protected historical files unchanged. No restart, full training, deployment or commit. See the new run notes for the proposed startup-UTF8 correction and limitations.

## FT-LCTX-03 outcome

EXP-20261110-002 UTF-8 and CPU padding-free checks passed. Baseline failed before training on token ID equality. CPU reproduction shows an added BOS retaining full target; actual failed IDs not captured. Zero optimizer steps, higher stages unattempted. All104 protected historical files unchanged. See run notes for limitations and proposed CPU preprocessing contract repair. No retry, full training, deployment or commit.

## FT-TOK-01 CPU contract audit

EXP-20261110-003 confirms legacy duplicate BOS using unchanged extracted preparation/masking functions. Proposed canonical-chat.v1 passes strict IDs/source/labels/causal-shift/EOT contracts;41 CPU tests pass. Actual response-only helper replaces padding-free collator with Seq2Seq despite flag. All143 protected historical files unchanged, CUDA uninitialized. Training preprocessing is NOT changed and no GPU restart is authorized by this audit. See run notes and DEC-018.

## FT-LCTX-04 canonical GPU outcome

EXP-20261110-004 canonical CUDA batch validation and512 baseline pass;2048 first profiled forward fails OOM/headroom,escalation stopped. Largest actual verified train sequence508. Profile shows math SDPA; Xformers disabled on sm120 by installed dispatcher. Checkpoint/offload effectiveness unresolved.175 historical protected files unchanged. See run notes/DEC-019. No full training,backend changes,deployment or commits.

## FT-ATTN-01 native attention outcome

EXP-20261110-005: native cuDNN SDPA passes GQA forward/backward with mask/causal forms; efficient SDPA passes only expanded KV; Flash absent from torch build. Default backend order selects math before cuDNN. Public process-scoped candidate needs no package change. Actual model ladder unattempted because host RAM15.685GiB <16GiB preflight gate.265 protected files unchanged. See notes for limitations, alternative environments and next bounded run; no full training or commits.

## FT-CUDNN-01 outcome

EXP-20261110-006 unprofiled512 passes canonical CUDA checks,3 updates and validation/reload. Separate profiler confirms cuDNN forward/backward; profiler-only harness failures remain disclosed.2K safety-stopped at1051MiB GPU headroom,larger stages unattempted.33 checkpoint flags false and sampled layer hooks show no recomputation.305 historical files unchanged. See notes/DEC-020; no full training or commit.

## Checkpoint lifecycle CPU result

FT-GC-01: EXP-20261110-007-checkpoint-lifecycle/notes.md records exact installed false-argument overwrite, isolated supported-interface correction and CPU tests. All GPU contexts INCONCLUSIVE because startup RAM was below16GiB. No model loaded; no savings/throughput claim. Next fresh experiment must verify actual model checkpoint/recompute/offload and cuDNN under the existing gates.

## FT-GC-02 measured result

EXP-20261110-008-checkpoint-context-feasibility: baseline508 tokens completed3 optimizer updates; actual layer0/31 backward recomputation observed and canonical CUDA batches correct. Checkpoint save fails because worker-local CheckpointConfig cannot be pickled. No retry;2K/4K/8K/16K unattempted. Raw failure and partial checkpoint preserved. New report is notes.md and metrics/report.json. No full end-to-end candidate pass; previously verified508-token baseline remains the limit.514 historical files unchanged.

## EXP009 durable completion

The original supervisor finished after chat loss. No worker remained and no successful stage was rerun. Five unprofiled stages and separate512 cuDNN profiler PASS, including actual recomputation, parameter changes, safe args serialization and adapter save/reload. Longest actual13494 tokens under configured16384; no exact16K stress. Estimated24,235/24,235 written-source documents fit by prior length audit, with eligibility/authorship caveats. All620 historical and346 original run artifacts unchanged. See experiments/EXP-20261110-009-serialization-context-feasibility/final_report.md. No full training, dependency changes, deployment or commit.

## Full-document pilot result

EXP-20261110-010-full-document-pilot completed the approved bounded workflow after user freed RAM.420 complete records retain ownership;384 train docs consumed once in24steps. Canonical CUDA supervision, finite gradients, effective recomputation, parameter updates, validation and save/reload pass. Val3.1074->2.7649.16 output cells;7valid judge pairs,1exact-quote-invalid pair retained. Style/coherence delta-0.0714 CI[-1.1429,0.8571]; no demonstrated persona benefit, no scale recommendation. More cap-limited pilot outputs and source-unsupported anecdotes warrant evaluator/factual-grounding follow-up, not full training. All981 prior experiment files and frozen inputs unchanged. See registered final_report.md/examples.md/figures. No dependencies/production scripts changed; no deployment/commit.

## FT-MTASK-03 readiness

EXP-20261111-008 holds the EXP-007 candidate fixed. Readiness is FAIL because available RAM is 4.977 GiB, 11.023 GiB short of the 16 GiB gate. The full-checkpoint peak fits in free disk. No validation-owned blog exceeds 2,048 tokens, so a long held-out set was not created and no family was moved. No model was loaded. See final_report.md.

## FT-MTASK-02 CPU repair

EXP-20261111-007 repairs authorship, sentence boundaries, and exclusion recovery without modifying EXP-006. Ordinary byline-free blogs remain eligible under the user-attested policy; 54 uncertain records are withheld; explicit collaboration and third-party bylines are excluded. Openings and continuations are 1,622 and 1,620. 12 CPU tests pass. Readiness is NOT_READY: 9.506 GiB available RAM is below 16 GiB, and no admitted validation document exceeds 2,048 chat tokens. No model was loaded and no training was started. See final_report.md.

## FT-MTASK-01 pretraining stop

EXP-20261111-006 reproduced the24,235 length denominator. Rejected candidate:9,161 train/1,467 validation/1,435 test documents; not approved eligible counts. Explicit collaboration material remains; double-newline-only derivation produced7 opening/continuation pairs and severe repetition. StartupRAM9.776GiB fails16GiB gate.11 CPU tests pass, including rejection checks and real installed response masking. Zero optimizer steps, no model load/generation/judging. Preserve candidate evidence; do not auto-resume.

## FT-MTASK-04 resource refresh

EXP-20261111-009-resource-readiness-recheck passes three read-only resource samples and eight frozen candidate hash comparisons. Minimum RAM16.010GiB; disk11.508GiB versus1.359GiB checkpoint peak and2x margin. No model loading, training, inference or judging. The narrow RAM margin is not a guarantee for a later launch.

## FT-MTASK-05 timeout and recovery audit

Supervisor stopped at1800.25seconds; progress confirms99completed steps and1,212,571recorded supervised tokens. Checkpoint50and protected best copy are byte-identical; adapter runtime reload reproducedvalidation2.880375862. CPU audit validates448optimizer states at50,scheduler50,and RNG formats. BF16needs no GradScaler. Sampler next index800; custom cursor/history are not auto-restored by current wrapper. First checkpoint completed at16.64minutes, before timeout; no checkpoint100exists.49completed updates after checkpoint50are unsaved. No duplicate worker or continuation launched.54existing artifacts unchanged. Approval required for proposed isolated resume segment50to100.

## FT-MTASK-05 checkpoint-50 restoration

diagnoses/adapter-002 passed exact restoration of checkpoint 50 under a verification-only 8 GiB startup gate. Runtime floors stayed at 4 GiB RAM, 1536 MiB GPU headroom, 90% commit, and 4 GiB disk. All 448 tensors matched BF16 names, shapes, bitwise values, and parameter identity. Optimizer, scheduler, RNG, cursor 800, and global step 50 matched. Zero optimizer steps and zero forwards. Minimum available RAM during the load was 6.975 GiB. The 16 GiB training startup gate is unchanged, and step-100 training is not approved. Checkpoint-50 file hashes are unchanged.

## FT-MTASK-05 continuation to step 250

The user authorized completion through global step 250. continuations/segment-003 stopped at the 4 GiB RAM floor after step 126; checkpoint 100 is its recovery point. continuations/segment-004 failed the step-125 configuration round trip because save_total_limit was serialized as 0. continuations/segment-005 trained through step 125, then rejected the checkpoint because the raw adapter_config.json hash differed. The only difference was PEFT set order for target_modules. continuations/segment-006 compares the canonical adapter configuration, keeps save_total_limit at 3, and completed global step 250. Training status is PASS. Validation losses are 2.880375862121582 at step 50, 2.777651786804199 at 100, 2.7224552631378174 at 150, 2.7068326473236084 at 200, and 2.7042057514190674 at 250. The final and best adapter sha256 is 11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed. Recovery checkpoints 200, 225, and 250 remain, with the protected best copy. Do not start another epoch, generation, or judging.

## FT-SQRT-01

EXP-20261113-001 completed 250 steps with square-root loss. Final adapter sha256 is fab0626d84bff0fdd16164c1b4114f26926822684299280deefb0d9ebea7f752. Opening perspective moved away from the author and the interval excludes zero, so token-mean checkpoint 250 stays the comparison adapter.

## FT-TOPIC-01

EXP-20261113-002 finished 250 steps. Adapter sha256 is b988e7fca948b765f04dc7ff80a767f0ca0b32baa56325ff7f3fbb6eb35237b2. Topic-free social instructions did not replace token-mean checkpoint 250. Do not start another fine-tune.
