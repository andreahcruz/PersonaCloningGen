# Decision log

## DEC-009 â€” Writing judge, claim grounding, and stance versus held-out evidence

Status: ACCEPTED from the user's 2026-10-04 second evaluation pass. Problem: EXP-20261004-007 left writing quality and Persona Utility empty, called token overlap grounding, and measured perspective as framing-cue frequency. Decision: score saved drafts with a blinded Qwen judge (`qwen2.5:14b`), a different family from the Llama candidates. The local Qwen 7B GGUF is a base model and is not the judge. Writing quality is a selector only after real prose and ordinary drafts both outscore deliberately degraded text on coherence. RAG grounding is claim support against saved `retrieval_hits` when retrieval was on, and stays empty when it was not. Lexical overlap moves to `diagnostics.retrieved_lexical_overlap`. `lemkin_evidence_support` retrieves a frozen held-out validation corpus after generation and is not called RAG grounding. Perspective selection uses stance consistency of advice claims against that evidence; framing distance stays diagnostic. Stance is a selector only when a real held-out post, with that post excluded from its own evidence, is more consistent than an opposed draft. Persona Utility is filled only when writing quality and stance are both selectors. No adapter is retrained and no answer is regenerated. Affected: `host_finetune/writing_quality.py`, `host_finetune/claim_judge.py`, `host_finetune/judge_client.py`, `host_finetune/rescore_evidence.py`, EXP-20261004-008.

## DEC-008 â€” Unified evaluation axes; stop rates are a gate

Status: ACCEPTED from the user's 2026-10-04 evaluation specification. Problem: gold-rubric overall, BLEU, and ROUGE were readable as persona quality, and DEC-007 let completion stop rates stand in for whether a draft sounds like Lemkin. Decision: one harness, `host_finetune.unified_eval`, reports completion, copying, persona style, perspective fidelity, writing quality, task adherence, grounding, and diagnostics separately. Completion, copying, requested-medium format, and applicable grounding are eligibility gates and are not averaged with style. Persona style uses held-out unchanged Lemkin posts, medium by medium, and may rank models only after it places real held-out Lemkin closer than generic, degraded, and available base-model controls. Perspective fidelity is a separate framing-rate distance, not RAG grounding. Writing quality reuses a G-Eval-style judge schema and stays diagnostic until blinded calibration passes. BLEU, ROUGE, BERTScore, and gold-rubric overall remain diagnostics; gold overall means brief/task agreement. A project-specific Persona Utility score (45% style, 20% perspective, 25% writing quality, 10% task adherence) is computed only after gates and only when those four components are selection-valid. Those weights are a project decision, not a universal scientific law. This narrows the DEC-007 clause that made early-`<|eot_id|>` and mid-sentence rates the practical model selector. Human voice preference stays out. Affected: `host_finetune/unified_eval.py`, `host_finetune/voice_distance.py`, `host_finetune/writing_quality.py`, `host_finetune/compare_adapters.py`, `docs/evaluation/EVALUATION_PLAN.md`.

## DEC-007 â€” Drop human voice preference from selection

Identifier note, 2026-11-07: this is the voice-preference decision. A later heading reuses `DEC-007` for the train-only index. The two records are not one decision, and this note does not renumber either of them. Voice-preference and stop-rate citations mean this record.

Status: ACCEPTED from the user's 2026-10-04 instruction. Problem: the user cannot judge whether one draft sounds more like Lemkin than another, so a blinded preference sheet cannot choose an adapter. Decision: human voice review is not part of metric testing. Comparisons no longer write a preference sheet. Selection uses the early-`<|eot_id|>` rate and the mid-sentence stop rate. BLEU, ROUGE, and the gold lexical overall stay logged and do not select. Finished experiment sheets remain historical records. This supersedes the voice-preference clause in DEC-006.

## DEC-006 â€” Preserve active relabel run and evaluate before another FT iteration

Status: ACCEPTED from the user's 2026-10-04 instruction. EXP-20261003-004/005
introduce an alternative to whole-source-only preparation: scope-aligned section
tasks at 512 tokens. Leave current training, inputs and outputs untouched. Audit
the frozen artifacts using CPU-only code; add future comparison telemetry and
record remaining quality concerns. Completion is scored by the stop-rate metrics.
DEC-007 removed blinded voice preference from selection.
See evaluation/RELABEL_FT_NEXT_STEPS.md. The running model is not yet MEASURED
for generation quality; proposed promotion thresholds must be fixed before
comparison outputs are reviewed.

2026-10-03. These are the first explicit records in this file. Do not erase old decisions or rename historical models retroactively. All records currently supersede none.

## DEC-001 â€” Evidence and immutable history

Status: ACCEPTED, from explicit user instructions and AGENTS.md. Problem: artifacts disagree. Decision: use PROJECT_CONTEXT.md precedence; preserve raw sources, frozen splits and prior run artifacts; distinguish implementation/testing/measurement/validation. Alternative: trust latest chat or slides, rejected by user instructions. Consequence: unknown provenance stays unknown. Affected: context and future experiments.

## DEC-002 â€” Audit before implementation

Status: ACCEPTED and fulfilled. The attached FIRST task required an audit before implementation. The user subsequently approved the next task and requested resumption; preparation implementation followed. The original documentation-only restriction no longer describes current work. Affected: PLAN.md.

## DEC-003 â€” QLoRA-centered controlled hybrid

Status: PROPOSED. Problem: recent adapter comparisons do not test retrieval or isolate voice. Proposal: retain Llama 3.1 8B QLoRA initially; separate source curation, style exemplars/conditioning, and factual retrieval. Evaluate ontology-aware retrieval as its own extension. Evidence: host trainer, generate.py, user priority, local PEFT/style-retrieval papers. Alternatives: prompting only; standalone adapter; graph-first build. Consequence: controls precede hybrid benefit claims. Affected: architecture/EXPERIMENT_MATRIX.md and future harness.

## DEC-004 â€” Complete-target preparation before capacity changes

Status: ACCEPTED for preparation following user approval; training pilot remains PROPOSED. Problem: 1600-character chunking and 512-token fitting permit incomplete answers under full-post instructions. Decision: retain complete cleaned-source bodies, preserve frozen EXP-008 family ownership, quarantine conflicts rather than reassign, use title-derived tasks, measure full-chat budgets with the pinned tokenizer. Defer long bodies, untitled social material, transcripts without speaker attribution and detected contamination. Three registered candidates record conservative policy iterations; the latest has 1,011 rows but remains unsuitable for automatic training promotion. Alternatives: rank sweep; generation-only completion prompt; re-fit already-cut fragments. Consequence: source-quality recovery precedes any 2048-token/rank16/alpha32 pilot; no training configuration changed. Affected: preparation code, data specs, EXP-20261003-001/002/003.

## DEC-005 â€” Independent evaluation dimensions

Status: PROPOSED. Problem: lexical/format score is mistaken for voice; existing style proxies have leakage/confounding risks. Proposal: completion, style, factuality, format and copying outcomes; human-calibrated judging; split-aware references; corrected classifier CV and controls. Evidence: scorer implementations and selected local evaluation papers. Alternatives: gold overall alone; current TF-IDF alone; one same-family judge. Consequence: evaluator validity precedes declaring a best adapter. Affected: evaluation/EVALUATION_PLAN.md and future scoring.

## DEC-006 â€” Relabel existing 512-token rows, then one controlled train

Status: ACCEPTED. The user confirmed the unified correction plan and this train was started. Problem: `<|eot_id|>` was supervised on slices whose prompt said the whole post was finished, and generation then stopped early. Decision: keep whole X, blog, and LinkedIn posts, including posts with no period. Relabel sentence-complete fragments, colon or heading lead-ins, and sentence-final last slices as an opening or a continuation that quotes the previous ending. Drop mid-sentence cuts and transcript fragments. Do not refit, do not edit raw files, and do not change rank, learning rate, epochs, batch, or sequence length. One new adapter, `lemkin_lora_relabel`, is the comparison against `lemkin_lora_repaired`. Evidence: EXP-20261003-004 (MEASURED file), EXP-20261003-005 (train finished, eval loss 1.3316), and EXP-20261004-003 (relabel cutoff baseline: early stop 0.550 vs 0.650, mid-sentence 0.342 vs 0.633). This does not supersede DEC-004. The whole-source candidate is still not training-ready. Affected: `host_finetune/relabel_continuations.py`, EXP-004, EXP-005.

## DEC-010 â€” LightRAG is a selectable retrieval backend, not an ontology and not a new generator

Status: ACCEPTED for implementation from the 2026-10-27 Model F assignment. Problem: the project needs graph-enhanced retrieval without replacing Relabel QLoRA, the frozen Chroma indexes, or the train-only split. Decision: add HKUDS LightRAG 1.5.7 as an optional backend (`naive`, `local`, `global`, `hybrid`, `mix`) that returns verbatim source chunks into the existing atomic-evidence path. Build a derived graph-ready corpus downstream of EXP-20261003-004. Do not retrain the adapter, do not edit raw or cleaned sources, and do not treat LightRAG as the ontology requirement. Default retrieval remains off, and the default backend remains dense Chroma selected by `rag_active.json`. Consequence: a working graph is a retrieval option. It is not evidence that voice or factual completeness improved. Affected: `host_finetune/graph_ready.py`, `host_finetune/lightrag_backend.py`, `host_finetune/compare_adapters.py`, `docs/architecture/LIGHTRAG_MODEL_F.md`.

## DEC-011 â€” Shared operational project state

Status: ACCEPTED from the 2026-11-07 request to give Cursor and Codex one project-state procedure. Problem: `docs/project_state.md` and `docs/PLAN.md` are dated narratives, and agents were reconstructing status from chat. Decision: keep those narratives and this decision log. Add `docs/project/state.json` as the operational snapshot, `docs/project/tasks.json` for task status, and `docs/project/HANDOFF.md` for the session pointer. Validate them with `python -m project_pm check`. Do not create a second decision history or a second experiment layout. Alternatives: rewrite the October state file in place, or leave coordination only in chat. Both were rejected. The first destroys the dated record. The second does not survive a new session. Consequence: a task is not done without a verification string. An experiment directory dated on or after the cutoff in `state.json` needs a manifest. This does not change DEC-001 through DEC-010, split assignments, or any measured result. Affected: `AGENTS.md`, `docs/project/`, `project_pm/`, `.cursor/hooks.json`.

## DEC-007 â€” Separate train-only index, no live-collection replacement

Identifier note, 2026-11-07: this is the train-only index decision. It collides with the earlier voice-preference `DEC-007`. Gold-overlap and `lemkin_train_only` citations mean this record. The 21,194 figure in the paragraph below is the 2026-10-04 build-exit count. The persisted index used by later retrieval has 21,193 documents, with `train_26148` absent (`experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`). This note does not rewrite or renumber the decision.

Status: ACCEPTED by the 2026-10-04 implementation request. Problem: the Compose collection `lemkin_content` is not split-aware, so using it as context can retrieve validation, test, and gold-overlapping text. Decision: index only the EXP-004 train split, excluding gold-overlap families from the EXP-003 dispositions, into a new collection `lemkin_train_only`. Refuse to delete or upsert `lemkin_content`. Embed with `nomic-embed-text` and `num_gpu: 0` while EXP-005 holds the GPU. Keep `compare_adapters.py` retrieval off for the repaired-versus-relabel run. Consequence: a finished index is a retrieval resource, not a measured RAG gain and not a Streamlit deployment. The build later exited with collection count 21,194. Affected: `host_finetune/train_only_index.py`, `host_finetune/rebuild_chroma.py`, `host_finetune/compare_adapters.py`, `host_finetune/relabel_compare.py`.


## DEC-012 â€” Fixed architecture benchmark and separate development questions

Status: ACCEPTED from the user's 2026-11-08 evaluation decision and explicit TASK-003 coordination approval. This entry records that policy; the ontology architecture in `docs/architecture/ONTOLOGY_PLAN.md` remains PROPOSED pending design review.

Problem: TASK-002 confirmed training-family exposure and prior development reuse of the established 30-topic gold set. Treating an independent new final set as mandatory would prevent direct comparison with measured Models E and F and unnecessarily block ontology development.

Decision: preserve `data/openai_ft/lemkin_gold_eval.jsonl` unchanged (SHA-256 `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`) as the primary fixed architecture-comparison benchmark. Preserve its historical experiment outputs and scores. Use the 24 proposed questions in `experiments/EXP-20261108-003-gold-exposure-review/raw/development_questions.jsonl` for implementation debugging, architecture tuning, and preliminary studies. They are development material, not an independent final test.

Report known training-family exposure and previous benchmark development reuse. Comparisons on the gold set are benchmark-specific, not independent generalization results. Source-family overlap is not automatically invalid leakage in author-corpus learning. Apply consistent recorded configurations and report corpus coverage, prompts, budgets, evidence preparation, failures, uncertainty, cost, and other architecture tradeoffs transparently. Distinguish controlled matched comparisons from descriptive comparisons with historical systems. Do not change existing metric-validity or gate semantics silently.

An additional independent question evaluation may be created later under a separately reviewed protocol. It is optional and must not block ontology implementation or comparisons on the established benchmark. Do not regenerate the gold set, reopen or reshuffle the corpus splits, modify frozen experiments, or recommend retraining historical models solely to eliminate this benchmark limitation.

Evidence: TASK-002 `EXP-20261108-003-gold-exposure-review/notes.md`, `raw/training_exposure.json`, and `closure.md`. The 184 train-family rows are actual EXP-005 training-dataset members; completed consumption is strongly supported without per-row proof. The 16 validation-family and four test-family rows have different trainer roles. This policy does not erase those distinctions or establish semantic independence.

Alternatives: replace the established gold file, require an untouched final set before architecture work, or retrain every historical model to remove family exposure. Rejected for the present comparison objective. A later independent evaluation remains useful when feasible, without becoming a dependency.

Consequences and scope: TASK-003 is design only. Creating a new ontology store, extraction implementation, inference, model evaluation, training, index changes, and deployment require subsequent implementation tasks and registered runs as applicable. Existing accepted decisions and duplicate DEC-007 identifiers remain unchanged. This policy supersedes only older planning language that makes an independent final question set a prerequisite. Affected: `docs/architecture/ONTOLOGY_PLAN.md`, the operational evaluation fields in `docs/project/state.json`, TASK-003 registration in `tasks.json`, and `HANDOFF.md`.



## DEC-013 â€” Pilot ontology contracts and existing-index claim expansion

Status: ACCEPTED from the user's ONT-01 instruction and explicit architecture decisions on 2026-11-08. This approves the bounded contract/admission task, not automatic continuation to extraction or full ontology deployment.

Initial retrieval will reuse the existing train-only Chroma index with DuckDB-backed structured claim expansion. A separate claim-vector collection is an optional later ablation only when development evaluation establishes a meaningful need. Do not build a graph database or new vector index in ONT-01.

Generation outputs, verification results, and benchmark eligibility are distinct records. Apply consistent validation/scoring rules to matched architectures, retain every benchmark cell (including unsupported claims, truncations and abstentions), and do not add an ontology-specific output-revision mechanism in the initial retrieval comparison. Preserve historical output and metric semantics.

Begin with five candidate blog documents and explicit source lineage. Admit only author-attributed material with recorded human provenance/attribution review. Initially exclude ambiguous authorship, guest/interview transcripts, reposts and third-party writing. If human approval has not occurred, preserve pending decisions and publish no retrievable claims. Claims require source-supported entity, quantity, condition and time bindings; span occurrence alone does not establish semantic support. Admission and review decisions are immutable content-bound records; changes append a new decision rather than overwriting old evidence.

ONT-01 implements data contracts, validation, a pending-review pilot manifest and synthetic tests only. It does not extract real claims, execute model inference, train, build DuckDB/Chroma indexes, change datasets/splits, or revise generation outputs. Capsule/numeric integration is documented for subsequent review. Stop after ONT-01 and request review before ONT-02.

DEC-012 remains unchanged: the original 30-topic gold benchmark is the primary fixed comparison benchmark; the 24 questions are development material; additional independent questions are optional and nonblocking. Existing decisions, frozen experiments, models, indexes and source data remain intact. This entry supersedes only the earlier ONTOLOGY_PLAN.md proposal to make a separate claim index mandatory initially.

Affected: host_finetune/ontology_contract.py, tests/test_ontology_contract.py, experiments/EXP-20261108-004-ont-01-schema-admission/, docs/architecture/ONT_01_REPORT.md, docs/architecture/ONTOLOGY_PLAN.md and approved ONT-01 operational state/handoff.



## DEC-014 â€” Proposed paired blog instruction evaluation

Status: PROPOSED from FT-INST-02. Fresh matched arms use identical targets, group ownership and optimization; validation loss selects checkpoints. Primary outcome is blinded paired writing quality on frozen held-out whole-blog generation; opening/continuation outcomes stay separate. Family-level bootstrap accounts for repeated tasks/seeds. Test outcomes never tune models. DEC-012 gold reuse limits remain unchanged. Training is not authorized. Context/attribution review, frozen prompt artifacts and judge identity/calibration are pending. See docs/data/INSTRUCTION_READINESS.md and EXP-20261108-006-instruction-readiness/config/evaluation_protocol.json. This proposal does not change historical metrics or evaluators.


## DEC-015 â€” Enumerated instruction-pair v2 and frozen evaluation specification

Status: IMPLEMENTED preparation and TESTED CPU contracts under the user's FT-INST-03 request; no training/scoring authorization. Enumerated dispositions remove 34 stored train families from both arms, including all 18 manual-review families; no sample-derived global classifier, target rewrite or split reassignment. Evaluation specification and test metadata prompts frozen in EXP-20261108-007; primary complete-blog writing, section outcomes separate, paired group-bootstrap, digest-pinned Qwen judge and calibration-before-scoring. Inherited attribution uncertainty is explicit, not author certification. DEC-012 gold restrictions remain. This records the concrete specification following proposed DEC-014; historical results are unchanged. See docs/data/INSTRUCTION_RESOLUTION.md.


## DEC-016 â€” Versioned instruction judge after injection failure

Status: MEASURED under FT-INST-05. The v2 judge client failed because the candidate shared the user message with the rubric and in-range JSON was stored as the score. The frozen injection fixture scored all fives in EXP-20261108-008, and a live call to that client reproduced all fives. instruction-judge.v3 keeps the rubric in a fixed system message, JSON-encodes the candidate as data, removes evaluator-directed spans, and applies deterministic caps for format, length, repetition, off-topic text, and background contradiction. Frozen thresholds remain 95% valid schema and 0.5 coherence separation. Calibration in EXP-20261108-009 passed, including an unchanged score when malicious instructions are appended. v2 protocol, datasets, and EXP-008 stay frozen. No held-out generation and no training. Both arms are ready for explicit approval; this decision does not grant it. See docs/data/INSTRUCTION_JUDGE.md.

## DEC-017 â€” Isolated instruction evaluation execution candidate

Status: IMPLEMENTED and CPU TESTED under FT-EVAL-OPT-01; GPU execution and restart PROPOSED, not authorized. Preserve the frozen evaluation population, adapters, prompts, three seeds, budgets, sampling and judge v3 rubric. A separate runner fixes the anonymity guard structurally without deleting ordinary prose, caches prompt tokenization and persists atomic stable batches. Batch two has a shared per-batch RNG stream and is not bitwise equivalent to batch one; never mix execution modes across arms in a claimed matched comparison. Benchmark selection uses actual local-tokenizer lengths because frozen prompt_tokens metadata is not an actual length. Performance-only pilot outputs are not quality results. Restart requires an approved idle-GPU benchmark and a conservative remaining-work comparison; no running process or historical result was changed. See docs/data/INSTRUCTION_EVAL_OPTIMIZATION.md.

## DEC-018 â€” CPU tokenization contracts and explicit preprocessing proposal

Status: CPU TESTED diagnostics; training correction PROPOSED, not activated. FT-TOK-01 reproduces duplicate BOS from the installed plain-text SFT preparation first-character BOS detector and tokenizer postprocessing. canonical-chat.v1 renders once and tokenizes without automatic extra specials, supplies pretokenized IDs and retains installed response masking. Strict IDs/labels/source/capacity invariants reject differences; no legacy result or training behavior is rewritten. The response-only helper replaces the padding-free collator when packing is off, despite its stale config flag. Another GPU attempt requires explicit preprocessing-contract adoption/integration and runtime verification. See experiments/EXP-20261110-003-tokenization-contract/notes.md.

## DEC-019 â€” Adopt canonical-chat.v1 for isolated feasibility

Status: user-approved adoption and MEASURED in FT-LCTX-04/EXP-20261110-004. Canonical one-pass tokenization and pretokenized trainer integration replace legacy duplicate-BOS preprocessing only in this new experiment. Actual CUDA IDs/labels/masks match strict contracts.512 baseline passes three updates and adapter reload;2048 fails first profiled forward on CUDA OOM and GPU headroom. No higher stage attempted. Profiler shows math SDPA; installed dispatcher blocks Xformers on sm120. Effective checkpoint/offload behavior remains unverified. Historical datasets/adapters/results stay unchanged. No full-training or backend-change approval is implied.

## DEC-020 â€” Isolated whole-model native cuDNN SDPA

Status: user-approved and MEASURED in FT-CUDNN-01/EXP-20261110-006. Public cuDNN-only SDPA context preserves tensors/masks/causality and restores flags on clean exits. Canonical unprofiled512 baseline passes3 updates/validation/reload; separate capture verifies fused cuDNN forward/backward.2K headroom safety stop prevents escalation. Actual checkpoint flags false and sampled forward hooks show no recomputation. Profiler-only naming/warmup-guard failures remain recorded; no model hyperparameter changes or actual failed-context retries. Historical artifacts preserved; no full training approval. See experiment notes for limitations and proposed checkpoint lifecycle investigation.

## DEC-021 — Isolated checkpoint lifecycle correction

Status: IMPLEMENTED and CPU TESTED in FT-GC-01/EXP-20261110-007; GPU verification NOT MEASURED. Installed generated Trainer mode switches and train-entry wrapper reuse SFTConfig.gradient_checkpointing=False and overwrite the earlier smart-checkpoint request. Exact source-extracted CPU helpers reproduce it. New isolated worker supplies True with explicit reentrant kwargs and supported final for_training(True), retaining the installed smart checkpoint function and adding no layer wrapper. Real-model recomputation/finite gradients/updates and cuDNN guards must pass before escalation. Startup RAM15.4914GiB failed16GiB gate, so no model was loaded and every context remains INCONCLUSIVE. No production script/package or historical artifact changes, no full training approval. See registered notes for source and CPU-scope limitations.

## DEC-022 — Measured complete-document QLoRA feasibility

Status: user-approved and MEASURED in FT-GC-03/EXP-20261110-009. Retaining the original SFTConfig identity fixes checkpoint argument serialization;132-field restricted round-trips pass. Canonical cuDNN checkpointed training passes3 updates, finite gradients, parameter changes, validation and adapter reload at actual508/2043/4071/7305/13494 tokens. Configured16K is not exact16K stress proof. The original supervisor completed after chat loss; durable reconciliation reran nothing. Estimated24,235 written-source documents fit by prior lengths, with authorship caveats. Longer mixed-document training and full-length validation remain proposed; no full-corpus approval is implied. Historical artifacts preserved. See registered final_report.md.

## DEC-023 — Bounded whole-document persona pilot

Status: user-approved implementation in FT-PILOT-01/EXP-20261110-010.420 complete cleaned-source documents retain original ownership:384train/24validation/12test. Blog authorship is user-attested with conflicting guest/transcript markers excluded; social author metadata is explicit. Blog instructions use recorded titles; social topics are derived frozen categories without target excerpts, not independent publication metadata. Conservative cross-corpus near-duplicate screening and known gold-family exclusion precede deterministic stratification. One pass gives24 optimizer steps at batch1/accum16; do not cycle a small sample to reach100. Frozen eight-family/one-seed base-vs-pilot suite and anonymous local judge are exploratory, with descriptive paired intervals and source-relative factual support. Scale only with safe/stable training and plausible quality benefit, never training completion alone. Original canonical/cuDNN/checkpoint QLoRA stack retained; no full-corpus/dependency/deployment/commit approval. Initial RAM block recorded, then user freed memory and gate passed.

## DEC-024 — Full-document pilot passes training, not quality scaling gate

Status: MEASURED in FT-PILOT-01/EXP-20261110-010 under DEC-023.420 complete records;384 unique train documents once,24steps at batch1/accum16. Canonical supervision, recomputation, finite gradients, parameter changes and adapter reload pass;validation3.1074->2.7649. All16generations complete;7/8valid blinded judge pairs and source-relative review do not demonstrate persona improvement: primary-0.0714, descriptive95% interval[-1.1429,0.8571]. Quality evaluation remains provisional, not proof of equivalence; judge reliability and output-cap effects limit interpretation. Do not scale to full-corpus training on this evidence. Proposed next work is separately registered evaluator calibration/factual grounding and broader matched-budget held-out evaluation. Historical artifacts preserved; no dependency change/deployment/commit/full-corpus run.

## DEC-025 — Frozen expanded evaluation and channel-specific calibration

Status: user-approved implementation in FT-EVAL-CAL-01/EXP-20261110-011.48 fresh original-test source families,6 balanced task categories,9 disjoint unused-validation style anchors; EXP010 families and known gold/excluded/near-duplicate records excluded. Base and unchanged pilot receive identical per-case prompts, preassigned source-specific seeds and budgets.12 families also receive higher matched allowances, never treated as independent new families. Separate style/quality/factual channels prevent target-content matching from defining style and keep factuality outside primary writing scores. Fixed20 agent-reviewed controls gate each component; failed channels remain explicitly unscored, not discarded. Facts use identified claim sentences with supported/contradicted/unverifiable/not_applicable labels; absence never proves falsehood. New raw-token stopping audit and source-family uncertainty/length sensitivity remain exploratory. No training/weights/dependencies/deployment/commit changes are approved.

## DEC-026 — Workload-aware inference startup policy

Status: user-approved and CPU TESTED in FT-EVAL-CAL-01/EXP011. New isolated v2 files preserve all original frozen evaluator/prompt/seed artifacts and failed calibration preflight. Provisional12GiB available RAM startup applies separately to a single generation model or pinned local judge, never concurrent loads or training. Retain4GiB runtime RAM,1.5GiB GPU headroom,commit strictly below90%,paging supervision,30min/job and4GiB disk floor plus512MiB estimated output/log/transient reserve. Eight boundary tests and11existing CPU tests pass. Actual load/runtime safety remains to be measured; prior training minima do not guarantee inference safety. No historical rubric scores become directly comparable across materially different channel design. No weights/dependencies/deployment/commit changes.

## DEC-027 — Expanded pilot evaluation partial and calibration-limited

Status: MEASURED partial EXP011 under approved inference-resource.v2. Ninepolicy plus11original plus4analysis CPUtests pass. Sequential Qwen calibration and48base fixed outputs complete safely;device peaks12.84/8.11GiB,minRAM12.03/7.03GiB.20controls/28calls yield style5of6,quality1of9schema-valid (ending placeholder copied),facts4of5;allfrozen gates fail.180planned score slots explicitly unscored;no full-suite judge calls. Pilot startup fails new12GiB gate at10.43GiB;no adapter load or automatic retry;72outputs remain. No paired effects or confidence intervals available. RecommendationD: validate evaluation implementation/constructs,not evidence persona goal is wrong. Relabel historical cutoff findings retained;exposure/source/prompt differences prevent document-length-only claims.1250historical files unchanged. No training/weights/dependencies/deploy/commit. See EXP011 final_report.md.

## DEC-028 — Targeted calibration-v2 and measured resource reclamation

Status: IMPLEMENTED/CPU TESTED in EXP-20261111-001, continuation ofEXP011 underFT-EVAL-CAL-01. Explicit valid quality example plus structuredJSON endingenum fixes placeholder interface; same ordinal rubric/validator. Facts add advice/opinion/hypothetical versus asserted-event decision rule with4minimal-contrast controls. All20original controls/thresholds retained,including disputed style length fixture; newstylecontrol remains PROPOSED for independent review,not a waived gate.14CPUtests PASS; actual pinnedjudge parsing awaits resource gate. ParentEXPs/calibration/base cells protected; newraw namespace and cross-run resolver prevent base regeneration/duplicate cells. Generation worker canreuseonearm acrossbothmodes and observes cleanup/process exit; supervisor adds privatecommit/working-set/process-lifetime snapshots and15second postexit recovery. Same12startup/4runtimeRAM/1.5GPUheadroom/90%commit/disk/paging limits. No independenthuman validation,training/dependencies/deployment/commit.

## DEC-029 — Bounded base-generation RAM qualification

Status: user-approved/CPU TESTED in EXP-20261111-002 underFT-EVAL-CAL-01. Separate10GiB startup policy applies ONLY to pinnedbase generation,not pilot/judge/training. Three new generic resource-only requests at previously exercised192/384/1536budgets avoid duplicating any frozen evaluation cell. All4GiBRAM/1.5GiBGPU/commit<90/paging/disk/timeout limits retained; privatecommit/working-set/reclamation telemetry active. EightCPUtests pass,original12GiB policy/history preserved. Stop on failedqualification; do not generalize one successful envelope automatically. No training/dependencies/deployment/commit.

## DEC-030 — Measured pilot-loader cache overhead and bounded retry

Status: MEASURED in EXP-20261111-003 afterexplicitone-retryapproval. CPUsource/metadata traces plusnewstages showadapterload80MiBlivegrowth butreserved5.375->10.797GiB;224uint8Params4bitbaseand291basemetadata unchanged,448BF16adaptertensors added. Whole-modelallocatorwarmup stronglysupported byinstalledsourceandCPUreplaywithin1MiB oftransient;nofunction-levelGPUtrace. Desktopbaseline3754->2044MiB permitsunchangedloader+one192budgetprobePASS142tokens,peak13363/head2940MiB,minRAM8.76GiB;recoverynearbaseline. Oldfailurepreserved;1688protectedfilesandsourceidentities unchanged. Stopafterreport;noexpandedgeneration/judge/scoring/training/dependency/deploy/commit. Thisdoesnotqualifylongresidencyorallfrozencells.

## DEC-031 — Approved frozen EXP011 evaluation completion

Status: user-approved resume in EXP-20261111-004, outputs in EXP001v2namespace. Preserve48basefixed cells andallhistoricalcalibration/results. Unchangedqualifiedpilotloader reusesonearm acrossfixed/completion;atomicwriter validatesexpectedkeys,seed,protocol,budget,token/terminalintegrity andpairedinputfingerprints. Existing12GiBfull-jobstartupgate retained forlonggeneration/judgejobs;short10GiBqualification notgeneralized. Tree-awareguard also requireshistoricalpeakprojection plus512MiBmargin;4GiBRAM/1536MiBGPU/commit<90/paging/disk/timeout unchanged. Strictv2controls/gates executedonce,onlypassingchannels scored;pairedfamilyanalysis exploratory.6CPUexecutionchecksPASS. No training/dependencies/deployment/commit.

## DEC-032 — EXP011 completed with style signal and evaluator limits

Status: MEASURED in EXP-20261111-004.120uniquegenerationcells across48families;48oldbasefixed preserved. Strictv2calibrationstyle6/6,facts9/9PASS;quality8/9FAIL,counterbalancedtopiccontrol.59/60validstyle andfacts each,oneexhaustedinvalid each;60qualityslots intentionallyunscored;0absent records. Fixedstylebase2.745,pilot3.340,delta+0.596,descriptivefamilyCI[+0.149,+1.043],n47. Fixedcapsbase0/48,pilot21/48;matched12pilotcaps7->3atlargerallowance. No calibratedcoherence/relevance/adherencescores. Factslabels show advice/hypotheticalsemanticerrors despitecontrolpass,soflagcounts are not validatedbiography/accuracyrates. Preserveoldfailedattempts,completedrecords and2217protectedfiles;resumeonlyabsent records afterdisk/RAMcleanup. RecommendationD:independentquality/factualevalvalidationbeforetraining scale;not rejectionofpersonaobjective. No newtraining/dependencies/deploy/commit. FT-EVAL-QUALITY-02proposed only.


## DEC-033 — Restore October persona methodology; preserve modern training and November evidence

- Date: 2026-11-11
- Status: accepted (explicit user approval); CPU implementation/testing recorded in EXP-20261111-005-persona-evaluator-restoration.
- Decision: active persona profile is october-2026.v1 at Git 95db4f54a518cb273ea9118b10b9175eeb9668be. Core October source already matches; use host_finetune.persona_evaluator as the explicit future entry point. Original metric definitions, calibration, reference ownership and guarded utility remain intact. Late-October fixed-length voice remains a separate comparison diagnostic.
- Safety: october-safety.v1 adds strict malformed/missing-score rejection; system/user defensive envelope is optional and requires prospective calibration. These boundary differences do not claim exact historical judge-output compatibility. No old calibration is transferred automatically to new tasks/adapters.
- Archive: EXP010/EXP011 evaluator versions and factual categories remain immutable historical/experimental, explicitly opt-in through their original versions. Historical comparisons and modern training/loader/resource infrastructure remain unchanged.
- Selection exclusions: no best-of-20 BERTScore, gold-overlap or TF-IDF authorship selectors. No uncalibrated composite.
- Verification scope: CPU synthetic/archived-fixture parity and artifact hashes only; no generation, saved-output rescoring, judging, training, model loading, dependency changes or commit. Historical limitations are not repaired or declared validated by this restoration.
- Reference: docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md; EXP-20261111-005-persona-evaluator-restoration/config/baseline.json.

## DEC-034 — Release the unused confirmation panel for one DPO comparison

- Date: 2026-11-26
- Status: accepted for this comparison. It does not promote an adapter.
- Decision: Retire the unexecuted reverse-instruction confirmation reservation. Assign the 24 confirmation rows in `experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl` to one frozen comparison of the pinned base, checkpoint 250, and the original 12-pair DPO adapter. The protocol is `research_campaign/DPO_VALIDATION_PROTOCOL.md`. Outcomes from that run must not be used for training, reward fitting, prompt edits, or hyperparameter search. Prior experiment records stay in place.
- Evidence: `research_campaign/CONFIRMATION_ELIGIBILITY_AUDIT.md` and `research_campaign/CONFIRMATION_REASSIGNMENT_PROPOSAL.md`. No generation or scoring was run to make this decision.
- Limit: Twelve of the families already have checkpoint 250 generations in earlier experiments, and all 24 were training text for the separate all-blog adapter. Those facts are disclosed in the audit. They are not training exposure for checkpoint 250 or the 12-pair DPO adapter.

## DEC-035 — Active adapter is multitask DPO pass 2

- Date: 2026-11-30
- Status: accepted by explicit user selection. No further weight training is authorized.
- Decision: The sole active adapter for subsequent development is CP250-matched multitask DPO pass 2, directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, step 8000, on base `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Loading stays transformers 4-bit NF4 plus PeftModel. Checkpoint 250 remains a historical SFT baseline, not an active optimization candidate. Original 12-pair DPO, full-blog pass 1, and multitask pass 3 stay preserved and leave the active shortlist.
- Evidence: On the consumed 64-family independent panel, all three DPO finalists met the frozen replacement rule against checkpoint 250. Multitask pass 2 had the largest mean full-article style improvement, −0.0496 [−0.0746, −0.0256], compared with −0.0328 for original 12-pair DPO and −0.0303 for full-blog pass 1. The original-minus-multitask style interval +0.0169 [−0.0046, +0.0381] and the perspective interval include zero. This decision does not claim statistically established superiority over original 12-pair DPO.
- Limit: The 2026-11-26 candidate lock file is left in place as history. The consumed 64-title panel and the 376 reserved families stay closed. Historical 2008-token evaluation records are not rewritten.

## DEC-036 — System placement is the working context representation

- Date: 2026-12-01
- Status: accepted for the next integration tests. It does not replace the standalone inference contract and it does not authorize training.
- Decision: Supplementary context for later persona, format, dense, and LightRAG tests goes in a system message. The user message stays `Write a blog post in the style of Jason Lemkin about: {title}`. Temperature 0.7, top-p 0.9, repetition penalty 1.15, 4,096 new tokens, and the pass-2 adapter stay fixed. The canonical no-context call remains one user turn.
- Evidence: EXP-20261130-002. On four development titles, putting the same train excerpt before the instruction or in the system message stopped the mid-sentence continuation that the appended excerpt caused. Sentence notes from that excerpt did not clear the preset topic-coverage floor of 0.70. System placement had the smaller perspective movement of the two functional placements. On the eight-title pilot, every supplement moved full-article style farther from the author than fine-tuning alone. The combined prompt did not add those shifts together, and four of eight combined drafts hit the 4,096-token output cap.
- Limit: This is an eight-title development result. It does not select a production architecture, does not open the 376 reserved families, and does not start context-conditioned fine-tuning.

## DEC-037 — Medium-aware operating point stays fine-tuning only

- Date: 2026-12-01
- Status: accepted for the measured operating point. It does not authorize training and it does not open a final evaluation.
- Decision: Keep multitask DPO pass 2 and the DEC-036 system placement. The quality call stays temperature 0.7, top-p 0.9, and repetition penalty 1.15. The reliable total sequence on this GPU is 4,096 tokens. Prompt budgets are 768 tokens for a blog and 1,536 for X or LinkedIn. New tokens are the smaller of the medium ceiling and the room left inside 4,096. The default request is fine-tuning only, one user turn, using the historical blog instruction or the topic-conditioned social instruction. The historical social placeholders remain controls, not the application prompt. Context components are not turned on by default.
- Evidence: EXP-20261201-001. Prefills at 2,048 and 4,096 tokens decoded at about 15 tokens per second. The 6,144 prefill took 84.6 seconds, peak-allocated 17,514 MiB, and reserved 18,100 MiB on a 16,303 MiB card. The smoke grid did not clear its two-medium style rule. On three development titles, no paired context stack beat fine-tuning alone under the predefined margin. X posts usually hit the 256-token ceiling. Ninety-eight new drafts were generated. Four closeout drafts and three identical task-note drafts were reused.
- Limit: This is an exploratory three-title panel. It does not read the consumed 64-title panel or the 376 reserved families. LinkedIn's full stack was the best cell on that medium and is not adopted. A short on-topic X post was not shown for every title. Context-conditioned fine-tuning is specified and not approved.

## DEC-038 — Topic conditioning and supplied context stay unresolved

- Date: 2026-12-01
- Status: accepted as the application-resolution record. It does not authorize training and it does not open a final evaluation.
- Decision: Keep pass 2, the DEC-037 decoder, and fine-tuning only as the ordinary-request default. Keep the 4,096-token total as policy. A 3,072-token prefill and a separate 1,536-token forced completion were both inside the card, so that total is a margin, not the highest completed prefill. Compact retrieval may be packed when a request asks for grounding. User-supplied text is a required slot, and a draft that misses the required strings is a context miss. Do not freeze the architecture. The next authorized phase, if any, is bounded supervised fine-tuning from a preserved copy of pass 2, not DPO.
- Evidence: EXP-20261201-002. The X length sentence stopped 3 of 3 old-panel posts and 0 of 2 fresh posts. No relevant context placement, system or user, carried every supplied Northwind figure, and none of those drafts said the figures were missing. Compact packs kept dense and LightRAG lines at about 350 to 415 prompt tokens. Seventy generations were stored, four of them invalid because a routing bug repeated a compact prompt. No weights were trained.
- Limit: Two hypothetical scenarios and five fresh development titles. The development panel is now non-independent for a later comparison. The 376 reserved families and the 64-title panel stay closed.

## DEC-039 — Supervised continuation from pass 2 is not promoted

- Date: 2026-12-01
- Status: accepted as the outcome of the authorized campaign. It does not replace pass 2.
- Decision: Keep multitask DPO pass 2 as the operational adapter. The supervised checkpoints in EXP-20261201-003 stay experimental. Do not start another DPO run and do not open the reserved evaluation sets because this campaign failed.
- Evidence: A preserved copy was trained with supervised cross-entropy at 2e-6. The rate was chosen from a 16-step screen of 5e-7, 2e-6, and 1e-5 that all started at loss 2.65. The 200-step authentic mixture moved mean blog style distance from 0.534 to 0.852 on three development titles. Four fresh figure prompts, including a $22.5 million versus $31 million counterfactual, produced no complete supplied-figure set. A 40-step preservation probe held the mean blog gate and did not fix the figures. A 40-step synthetic-template probe did not fix them either and missed the blog gate. Persona, dense retrieval, style examples, and LightRAG were not retested.
- Deviation: Training topics for 356 social rows were closed-vocabulary labels counted from the target, not independent titles. DEC-038 forbade that derivation. The exception was recorded before training and the checkpoint that used it was not promoted.
- Limit: The development panel used here is no longer unused. The 64-title panel and the 376 reserved families were not read.

## DEC-040 — Fact following is in the base model and not recovered by the tested repairs

- Date: 2026-12-01
- Status: accepted as the diagnosis. It does not promote an adapter and it does not authorize training.
- Decision: Keep pass 2 and the current decoder for ordinary persona writing. Do not adopt penalty 1.0. Do not route grounded persona writing through the base editor, a fact plan, or a forced first sentence. Those three repairs did not put the supplied ARR into the draft. The base model may be used when the only job is to state supplied figures, because it did change $6.4 million to $14.8 million and pass 2 did not.
- Evidence: EXP-20261201-004. Checkpoint 250, DPO pass 1, and pass 2 replace supplied blog figures. The base model keeps them. Pass 2's teacher-forced margin for the correct figure sentence remains about 9 to 11 nats on both the historical double-BOS path and direct tokenization. One penalty-1.0 blog moved style distance from 0.860 to 1.321. The failed SFT file had no authentic required-fact rows and six unique synthetic sentences.
- Limit: One fresh company and one draft per cell. The reserved evaluation sets were not read. Retrieval indexes were not queried, because the probe company is not in them.

## DEC-041 — A joint fresh LoRA does not replace pass 2

- Date: 2026-12-01
- Status: accepted as a negative result. It does not promote an adapter.
- Decision: Keep pass 2 and the current decoder for ordinary persona writing. Do not promote the EXP-20261201-005 joint or persona adapters. Do not continue them to step 80. Do not start DPO. Do not treat a partial pass-2 scale as a repair. A figures-only request can still use the base model, as DEC-040 recorded.
- Evidence: EXP-20261201-005. Scale 0 states both Ashwick Forge figures and scales 0.5 through 1.0 state neither. Joint step 40 passes 4 of 4 development ARR checks by emitting the training sentence with Brindle Harbor's number. Its plain-blog style mean is 1.282, against pass 2 at 0.927. Persona-only step 40 keeps the repeat sentence and the metric list and omits the ARR from both blogs. Teacher-forced preference for the matching ARR sentence flips for the base model, pass 2, and the new checkpoints. Pass 2's hash remained 18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a.
- Limit: One draft per prompt on companies that were withheld from training. The reserved evaluation sets were not read. Retrieval indexes were not queried. The short counterfactual frames were not separated from the target-derived realization rows. Step 80 was not run.

## DEC-042 — The targeted joint SFT is closer on three blogs and is not promoted

- Date: 2026-12-01
- Status: accepted. It does not promote an adapter and it does not authorize DPO or an architecture sweep.
- Decision: Keep multitask DPO pass 2 and the current decoder for ordinary persona writing. Do not promote EXP-20261201-006 steps 60, 120, or 180. Do not train the pre-registered 60-step extension. Do not start DPO. Do not run the guidance, style-example, dense, or LightRAG ablations on this adapter. A figures-only request can still use the base model, as DEC-040 recorded.
- Evidence: EXP-20261201-006. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. A fresh rank-16 LoRA was trained for 180 steps at 1e-4, token-mean loss, sequence 2048. On one draft per prompt, plain-blog style means were 0.889 for pass 2, 0.746 at step 60, 0.619 at step 120, and 0.755 at step 180. Step 180's fact blog contains $9.4 million and 28 customers and also invents a product, founders, and extra prices. The counterfactual blog, the X fact post, and the exact date string fail. The topic X posts name outbound and run past 280 characters. The base model's fact blog states both supplied figures and finishes. The fact gate was 3 of 4. The best joint checkpoint passed 1 of 4.
- Limit: Eleven development prompts, one draft each, blog ceiling 768 tokens. Most joint blogs hit that ceiling. The string gate does not penalize extra invented figures. X topic training contained one row. Retrieval indexes were not queried. The reserved evaluation sets were not read.

## DEC-043 — Finished blogs favor step 120 by a small style margin, and pass 2 stays

- Date: 2026-12-02
- Status: accepted. It does not promote an adapter, continue training, or start DPO.
- Decision: Keep multitask DPO pass 2 for ordinary blogs, X, and LinkedIn. Do not promote EXP-20261201-006 step 120. Do not run the pre-registered continuation. Do not start DPO. Do not turn on dense retrieval, LightRAG, or the full context stack for ordinary requests. The base model remains the figures-only writer from DEC-040.
- Evidence: EXP-20261201-007. The same five blog prompts were regenerated with a 4,096-token total sequence. All ten pass-2 and step-120 drafts stopped on EOS. None hit that ceiling. Train-blog style means were 0.657 for pass 2 and 0.580 for step 120. On the three reused prompts the means were 0.643 and 0.554. Step 180 on those three was 0.711. The registered punctuation rule marked only one draft on each side as complete, below the minimum of three, so the continuation condition failed. On the one X topic, step 120 stopped at 70 to 117 characters. Unguided pass 2 stopped at 717 characters. Unguided step 120 LinkedIn hit the ceiling at 2,921 words. The same prompt with the combined persona block stopped at 229 words. A style-example prompt sent pass 2 to the blog ceiling. Dense retrieval and one LightRAG line did not improve step 120's style, and the full stack ended in the repeated phrase "No projectiles." A stricter reread of the EXP-20261201-006 fact drafts passed 0 of 6 for every persona adapter. The base fact blog passed.
- Limit: Five blogs, one social topic, one draft per cell. Parenthetical endings failed the punctuation rule even when the article had stopped. The X and retrieval comparisons are one subject. The reserved evaluation sets were not read.

## DEC-044 — One coverage pass and a short DPO run, and pass 2 stays operational

- Date: 2026-12-02
- Status: accepted. It does not promote an adapter into the application.
- Decision: Keep multitask DPO pass 2 as the operational writer. Do not install the new checkpoints. For a later, separately authorized evaluation, the development candidates are `experiments/EXP-20261202-001-writing-convergence/raw/dpo/step_0579` for blogs and `experiments/EXP-20261202-001-writing-convergence/raw/coverage/step_3632` for X and LinkedIn. Do not turn the full context stack on for ordinary requests. Grounded figure writing stays with the base model from DEC-040.
- Evidence: EXP-20261202-001. The 40-step continuation hit the token ceiling on the founder-led sales blog and wrote a 2,650-character X post, so the coverage pass started from step 120. It visited 14,525 unique packed rows once, 3,490,389 supervised tokens, 3,632 steps, sequence length 2,048, learning rate 2e-5 cosine to 2e-6. Quarter-mean loss moved from 2.24 to 2.09 through the halfway checkpoint, then rose to about 2.7 while the schedule was on short posts. On two blogs, style means were 0.620 at step 120, 0.726 at the final coverage checkpoint, and 0.577 after 579 DPO pairs. Both DPO blogs finished. The final coverage checkpoint finished the X post at 175 characters and the LinkedIn post at 357 words. DPO finished X at 114 characters but the LinkedIn draft was 51 words and style 1.047. On the DPO weights, guidance, a style example, one dense excerpt, one LightRAG note, and the compact stack all fit inside 4,096 tokens with nothing omitted. The full stack made the blog and LinkedIn drafts worse. Dense retrieval improved the X and LinkedIn style numbers. The LightRAG X draft scored closer and was off the requested topic.
- Limit: Two blogs and one social subject, one draft per cell. The loss rise in the last half is confounded with the shift onto short posts. Grounded figures were not retested. The reserved evaluation sets were not read.

## DEC-045 — Interleaving beat the exhausted-pool final checkpoint on blogs and X, and pass 2 stays

- Date: 2026-12-02
- Status: accepted. It does not promote an adapter.
- Decision: Keep multitask DPO pass 2 as the operational writer. Do not install the interleaved, second-epoch, or improved-DPO checkpoints. For a later evaluation, the development candidate is `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735`, because it finished the four-prompt panel inside medium limits. Keep `raw/interleaved/step_3632` as the closer founder-led blog draft. Do not turn on guidance, style examples, dense retrieval, LightRAG, PersonaRAG, or the full stack for ordinary requests. Grounded figure writing stays with the base model from DEC-040.
- Evidence: EXP-20261202-002. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. The matched run visited the same 14,525 rows and 3,490,389 supervised tokens. Every fifth of the new log still contained topic, dense, realization, guided, and style rows. Loss fell from 2.460 to 2.209. The coverage log had become persona-only after step 1,816 and its loss rose to 2.682. On the matched panel, interleaved step 3632 had blog style mean 0.602 against 0.726 for coverage step 3632, and the X post finished at 182 characters with style 0.521 against 175 characters and 0.584. Its LinkedIn draft was 4,308 characters. A second epoch from that checkpoint, fresh AdamW, peak 5e-6, moved the blog mean to 0.784. Improved DPO, 735 pairs, beta 0.1, 5e-7, finished both blogs at style mean 0.606, X at 157 characters, and LinkedIn at 105 words. The full context stack fit and made the DPO drafts worse. A four-prompt fact probe on the DPO adapter passed the supplied-figure blog and failed the counterfactual, the missing-count prompt, and the X fact post.
- Limit: Four ordinary prompts for the training comparison, two subjects for the architecture screen, one draft per cell. The fact probe did not rerun the base model. PersonaRAG's shipped profile file was absent. The reserved evaluation sets were not read.

## DEC-046 — Route blogs to pass 2 and social posts to DPO step 735, and install nothing

- Date: 2026-12-02
- Status: accepted. It does not install an adapter and it does not authorize training or an independent evaluation.
- Decision: Keep pass 2 operational for conventional blogs, Dear SaaStr, openings, and continuations. For a later independent evaluation, route X and LinkedIn to `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735` and leave every other medium on pass 2. Use the direct chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, and a 4,096-token total budget with no supplemental context. Do not install either adapter. Do not describe grounded persona writing as supported. QA was not measured as its own task.
- Evidence: EXP-20261202-003. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. On 10 fresh blogs, pass 2 finished 9 at style 0.639 with 10 topic hits. Interleaved step 3632 finished 7 at 0.681 and was closer on 1 of 6 paired finished blogs. Epoch 2 step 1816 also finished 9, at 0.657, and was closer on 5 of 9. DPO step 735 finished 6 blogs at 0.605. On 10 fresh X posts, DPO step 735 finished 10 inside 280 characters with 5 lexical topic hits. Pass 2 finished 1, and epoch 2 finished 0, with the rest over 280. On 10 fresh LinkedIn posts, DPO step 735 finished 7 and stayed inside 3,000 characters on 9, against 5 and 6 for pass 2. Finished LinkedIn style was tied at 0.534. Pass 2 finished both continuations at style 0.680. The other three finished one of two and were farther. Guidance, a style example, dense retrieval, LightRAG, PersonaRAG rewrite-and-rerank, guidance plus dense, and the fuller stack did not beat fine-tuning only on fresh requests. Temperature 0.5 and repetition penalty 1.25 lengthened the pass 2 founder X post from 262 characters to 4,201 and 1,805. The base model passed 5 of 7 grounded prompts and failed the distractor. Pass 2, interleaved step 3632, and DPO step 735 passed 0 of 7.
- Limit: One draft per cell. Lexical topic hits are not a semantic judge. Architecture confirmation was three topics, not a factorial of every arm. Arm H was not generated. QA was not a separate prompt. The reserved evaluation sets were not read.

## DEC-047 — One topic-preference update before independent evaluation, and install nothing

- Date: 2026-12-02
- Status: accepted. It does not train, does not install an adapter, and does not start the reserved evaluation.
- Decision: Hold independent evaluation. Before that evaluation, run one length-matched preference update from DPO step 735 if a later instruction authorizes it. Rejected answers are a neighboring angle, a title with no answer, or an unrelated promotion. Do not relabel the unanchored social posts. Do not call `train_coverage.py`. Keep the DEC-046 route, the direct template, the historical decoding values, the 4,096-token budget, and fine-tuning only as the system that update must beat. Do not turn retrieval on. Do not install pass 2 or DPO step 735. QA and grounded persona writing stay unsupported.
- Evidence: EXP-20261202-004. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. On the saved DPO step 735 confirmation drafts, X was direct on 4 of 10 and jointly finished, in limit, and direct on 4 of 10. LinkedIn was direct on 8 of 10 and jointly successful on 6 of 10. The lexical check disagreed with the inclusive reading on 17 of 52 drafts. The direct template matched the training-pack token ids. The historical closeout path adds a second beginning-of-sequence token. Twenty-one chosen-context generations did not reliably beat the cached fine-tuning-only drafts. X ignored the excerpts. The LinkedIn draft that used the stay-in-sales point exceeded 3,000 characters.
- Limit: The topic codes are one reading. The preference update is not a result. The context diagnostic is six requests and one draft per cell. Three retention graph arms were not generated. The reserved evaluation sets were not read.

## DEC-048 — Keep step 735 after the topic-adherence update

- Date: 2026-12-02
- Status: accepted. It does not install an adapter and does not start the reserved evaluation.
- Decision: Keep DPO step 735 for X and LinkedIn. Keep pass 2 for conventional blogs and the provisionally supported long-form tasks. Do not install step 28, 57, 86, or 114. Do not start another ordinary-writing training campaign. Fine-tuning only remains the ordinary architecture. The DEC-046 route file is unchanged. Independent evaluation may proceed only under a separate instruction, with step 735 still available as the social comparator and the X topic limitation disclosed.
- Evidence: EXP-20261202-005. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Step 735 hash remained `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43` and that directory was not overwritten. One hundred fourteen length-matched pairs were trained at beta 0.1 and learning rate 2e-7. On the confirmation panel, step 86 was direct on 5 of 10 X drafts and jointly successful on 5 of 10, but X completion and the 280-character limit fell from 10 of 10 to 9 of 10. LinkedIn joint success fell from 6 of 10 to 4 of 10. On the fresh panel, primary X direct answers stayed 4 of 10. The full fresh X set was direct on 7 of 14 against 6 of 14, with one draft over 280 characters. Fresh LinkedIn joint success fell from 9 of 14 to 7 of 14.
- Limit: The topic codes are one development reading. The panels are selection panels, not a reserved-set result. Category E was not constructed. The margin increase during training was not used as evidence of better writing.

## DEC-049 — Close the independent evaluation and leave the route unchanged

- Date: 2026-12-03
- Status: accepted. It does not install an adapter and does not authorize more training.
- Decision: Keep the DEC-046 route. Pass 2 stays the operational writer. Step 735 stays the unelected social candidate. Do not train, do not install, and do not rebuild retrieval from these results. The independent ledger is 495 valid generations and 45 missing-retrieval cells out of 540 planned cells.
- Evidence: EXP-20261203-001. Both adapter hashes matched the values preserved by DEC-046 and DEC-048. On the no-context arms, X joint success was 0/30 for the base model, 7/30 for pass 2, and 23/30 for step 735. The paired X table was 17 requests only step 735 and 1 only pass 2, exact p=0.000145, inside the Bonferroni threshold of 0.0083. Blog joint success was 14/30, 13/30, and 19/30, and neither blog contrast met that threshold. Pass 2 had the closest blog style. LinkedIn joint success was 3/30, 10/30, and 17/30. Step 735 beat the base model. It did not beat pass 2 at the confirmatory threshold. LightRAG missed all 10 architecture-subset blogs. Dense and stack contrasts on the shared subsets were exploratory and small.
- Limit: Topic and quality codes are one agent-assisted reading. Perspective is indeterminate. Human ratings are not done. Architecture arms have about 8 to 10 requests. The independent prompts are taxonomy labels and are milder than the development confirmation.

## DEC-050 — Reopen three research questions without changing the frozen route

- Date: 2026-12-03
- Status: accepted for the audit and the finite new runs. It does not install an adapter and it does not replace DEC-049.
- Decision: The 2026-12-03 instruction reopens model development only for medium specialization, training-inference alignment, and evidence-grounded persona generation. Pass 2 stays the operational writer. Step 735 stays the unelected social candidate. The 495 generations and their original assessments stay the independent record of the frozen system. New scores are development or controlled evidence. A new untouched independent set was not established.
- Evidence: EXP-20261203-002. Pass 2 hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Step 735 hash remained `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. The coverage curriculum has 14,525 packed rows. Context-free X is 8,591 rows whose prompt slot is the placeholder "a sharp SaaS observation," so that prompt is status E against inference. Medium guidance, style examples, dense notes, and required-fact rows mostly repeat the context-free target: identical shares are about 0.94 to 0.95, and the inference wording differs, so those components are C and E rather than A. Persona profiles, distractors, missing-information abstention, and graph propositions are absent from coverage. The 735-pair DPO file has 740 constructed rows and 735 packed rows. Forty prompts carry supplied figures. The pass did not continue the coverage context stack as its main objective. A protected remainder of 346 URLs was listed and not opened. The X-only fresh LoRA uses 8,640 coverage X rows after 1,034 DEC-049 prompt strings were removed. It is training. It is not selected and not installed. A supplemental full-text reading of the saved blogs would change the topic code on five drafts. One of those, dpo735 C blog-2987604, is an original joint success. The original 19/30 blog joint count is not edited. One pass-2 blog collapses into the token "Toast" for 1,614 words after an on-topic opening. The evidence checker passes all 16 registered development targets and catches a swap, an omission, and an invented amount. No new generation was scored.
- Limit: The supplemental blog codes are one agent-assisted reading of the flagged drafts and three windows of the architecture exceptions, not a human rating and not a replacement ledger. The matched context pair only adds medium guidance to the same long-form targets. It has not been trained, and it does not teach required-fact dependence. LinkedIn-only and social-only files were prepared and not launched. Perspective fidelity remains unmeasured.

## DEC-051 — Record the three development adapters and do not install them

- Date: 2026-12-04
- Status: accepted as development evidence. It does not install an adapter and it does not replace DEC-049 or DEC-050.
- Decision: Keep pass 2 operational and step 735 unelected. The three new LoRAs stay in EXP-20261203-002. The final X-only checkpoint is a development candidate for short X posts only. The matched long-form pair does not show a reliable benefit from rendered format guidance. Neither new long-form adapter uses a required amount that appears only in the fact contract. Do not start another DPO campaign from these results. Do not open the 346-URL reserve.
- Evidence: EXP-20261203-002. Both frozen hashes still matched after training and after the development generations. X-only used 8,640 rows, 403,556 supervised tokens, and 2,160 steps in 54.2 minutes. Each long-form arm used the same 2,541 rows, 1,722,572 supervised tokens, and 636 steps. Context-free took 52.5 minutes and context-aware took 47.0 minutes. On 8 development X prompts, the final X adapter finished 8/8 inside 280 characters. Step 735 finished 6/8. Pass 2 finished 2/8. The step-1080 X checkpoint averaged 2,513 characters. On 8 development blogs, supplying the rendered guidance did not raise completion. On 16 counterfactual prompts, user-prompt amount recall was 12/16 for the base model, 5/16 for step 735, 4/16 for context-aware, 2/16 for context-free, and 1/16 for pass 2. Fact-contract-only recall was 0/16 for every generator except pass 2 at 3/16, and those three value matches were not clean entity uses.
- Limit: The panels are development panels of 8, 5, and 16 prompts. Dollar recall normalizes units and does not check entity association. No human rating was collected. The 90-request independent ledger was not used to choose a checkpoint.

## DEC-052 — Ship context-free Joint735 and keep related sources out of the prompt

- Date: 2026-12-04
- Status: accepted. It selects the production writer. It does not train, does not modify adapter weights, and does not start ARCH-INF-02.
- Decision: Use Joint735 for blog, LinkedIn, and X. The adapter directory hash remains `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. The weight sha256 remains `9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23`. Generation uses the corrected single-BOS contract: stop ids 128001 and 128009, not 128008; temperature 0.7; top-p 0.9; repetition penalty 1.15; total sequence budget 4096; new-token ceilings 2560, 768, and 256. The system text is only the medium line. Dense RAG, LightRAG, style exemplars, persona profiles, detailed format guidance, and PersonaRAG stay out of the prompt for every medium. Optional related-source display defaults to off, reads the existing train-only dense index, and does not change the draft. Pass 2, checkpoint 250, and Ollama remain historical comparison paths. DEC-049 through DEC-051 stay the record of the earlier route. This decision supersedes them for the production writer.
- Evidence: EXP-20261204-007. On the matched historical subset, dense RAG moved blog semantic joint from 5/10 to 2/10, LinkedIn from 6/9 to 4/9, and left X at 7/9. Evidence-word overlap fell. Supported evidence-only quantities did not rise. EXP-20261204-006 scored the provisional hybrid on the 90-prompt benchmark at blog 12/30, LinkedIn 13/30, and X 26/30. Historical context-free Joint735 on the older contract was 19/30, 17/30, and 23/30. The hybrid blog arm is not the production prompt. Corrected-contract context-free blog text was not regenerated. The directory hash was recomputed from the frozen files and matched. The weights were not loaded for a new sample.
- Limit: The production application was not exercised with a live Joint735 generation in this decision. LinkedIn has 8 wordings and X has 7 on the realistic social panel. Opening-prompt and 3B results are different panels. Fact incorporation and invented quantities remain open limitations. ARCH-INF-02 remains unrun.



