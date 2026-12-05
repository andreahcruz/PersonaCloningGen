# FT-CUDNN-01 — Whole-model native cuDNN feasibility

Experiment EXP-20261110-006-cudnn-long-context-feasibility. Unprofiled512 baseline PASS at508 real training tokens; fused cuDNN whole-model forward/backward verified in a separate capture. Unprofiled2048 stage FAIL on dedicated GPU-headroom safety floor.4K/8K/16K not attempted. No full-corpus training.

## Preconditions and isolation

No conflicting Python training/evaluation process was active; Ollama app/server existed without an observed GPU job. Initial preparation had18.84GiB available host RAM, about1370/16303MiB device use and15.29GiB free disk. All base/tokenizer files matched the existing pins (revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec). Canonical-chat.v1, NF4/BF16, rank16/alpha32 on seven projection groups, microbatch1, accumulation16, adamw_8bit and the established model/checkpointing settings were retained.16 copies of one actual train document fill each controlled accumulation cycle; these are not16 independent documents. Original source IDs and split families are recorded in config/selections.json and isolated dataset/split manifests.

The candidate is imported from EXP-005/config/candidate.py without modifying it. Its public sdpa_kernel(CUDNN_ATTENTION) context covers training, validation and reload. Four backend flags are checked before actual batches; Flash, efficient and math must be disabled and cuDNN enabled. Masks/GQA/scaling/causal behavior are unchanged. Flags were explicitly restored on clean baseline and profiler exits. The safety-terminated2K worker could not execute its finally block, but its backend state was process-local and died with the worker; no production/global settings persisted.

## CPU integration

Ten full real train/validation fixtures passed the integrated canonical preparation, exact IDs/labels/masks and negative target/capacity guards.41 existing contract/evaluation/judge tests passed. UTF-8 is inherited at supervisor/worker startup. Layer hooks and flags add lightweight observation, not checkpoint enabling or model changes. config/run.py is the original experiment harness; later source revisions and every failure artifact are retained rather than overwritten.

## Results by context

512 configured /508 actual train tokens: PASS. Canonical CUDA IDs/labels/masks match, one BOS at0,437 supervised targets including first causal-shift target and true terminal EOT. Three actual optimizer updates,48 finite microstep losses, three finite nonzero gradient checks and a representative LoRA B tensor change. Bounded509-token validation loss2.544642210006714 equals adapter-reloaded validation loss exactly. Adapter checkpoint/tokenizer save/reload passed. State tensors reside on cuda:0.

2048 configured /2043 actual train tokens: FAIL resource gate. The actual CUDA batch passed canonical correctness guards (1976 supervised tokens). During the first unprofiled training microbatch, sampled total GPU use reached15252MiB, leaving1051MiB (1.026GiB), below1536MiB. The monitor terminated only this worker. No optimizer step completed; no CUDA OOM traceback was observed in this run. Do not relabel this safety stop as an observed OOM. No profiling capture ran in this memory test. Exact PyTorch peak counters and post-step loss/gradient results were unavailable because termination preceded worker finalization; periodic total-device telemetry remains preserved.

4096,8192,16384: INCONCLUSIVE/not attempted after2K safety stop. The13494-token real longest train document was selected for16K but not executed. No synthetic16K stress case was generated or run.

## Memory and throughput

Unprofiled512: peak allocated7.835GiB; peak reserved8.355GiB including validation/reload; peak sampled total-device9.951GiB; minimum available RAM13.260GiB; peak commit37.297GiB; peak page-file use0.711GiB. Dedicated GPU headroom stayed at least5.970GiB. Stage wall37.406sec includes load/setup/training/validation/checkpoints. Optimizer steps6.314sec cold,4.717 and4.721sec warm. Warm mean4.719sec and aggregate1481.62 supervised target tokens/sec (16*437 per update). Correctness checks, hooks and diagnostic persistence are included; this is a short repeated-document smoke, not full-corpus throughput or long-run reliability.

Unprofiled2048: peak sampled device14.895GiB; minimum available RAM9.885GiB; peak commit40.356GiB (below90% of75.157GiB limit); page-file use0.711GiB; stage wall19.828sec, terminated during first training microbatch. No completed optimizer-step duration or target throughput exists. Do not report zero as measured steady-state throughput.

PDH Memory Pages Input/sec peaks10898.47 at baseline and707.16 at2K. These include mapped-file hard faults; they are not proof of page-file thrashing. Neither RAM/commit nor sustained paging-degradation limits caused termination. Periodic nvidia-smi snapshots do not guarantee prevention of an instantaneous headroom excursion;2K was stopped on its first observed below-floor sample and never accepted as safe.

## Independent profiler and harness limitations

After successful unprofiled512, a separate fresh worker was planned for a single-update profiler check. Attempt1 failed before model loading because the profiler tag expression referenced its own uninitialized local variable. That code and raw/512_profile.log are preserved. run_v2.py corrected the naming in a new source revision; a CPU execution of both exact worker-prefix branches passed. The memory baseline was NOT rerun or overwritten.

Separate profiler attempt2 completed16 forward/backward microbatches and recorded aten::_scaled_dot_product_cudnn_attention, aten::_cudnn_attention_forward, aten::_cudnn_attention_backward and cuDNN autograd events. No math SDPA operator was recorded. It measured7.756GiB allocated/8.039GiB reserved at the profiled step and9.797GiB sampled total-device use. Its first step took7.905sec versus6.314sec in the independent unprofiled cold baseline, but process/cold-start differences and sample size prevent treating this as an isolated profiler-overhead estimate.

The raw profiler worker status is FAIL because its generic parameter-change guard expected a weight change after ONE optimizer update. The unchanged cosine warmup has ceil(.03*1)=1 warmup step, so the first update starts at LR0 and no weight change is expected. This is a profiler-only harness criterion error, not a failed kernel or nonfinite gradient. It is not silently converted into a passing full training stage: metrics/512_profile2.json preserves FAIL/parameter_changed=false, while metrics/profiler_interpretation.json records the independently verified kernel outcome. CPU reconstruction in raw/profiler_lr_cpu_diagnostic.json confirms initial LR0, then1e-4 after the first scheduler step; saved optimizer metadata agrees with that later LR. Pre-update LR was not directly logged in the profiler worker. The three-update memory baseline independently verifies actual parameter changes.

No optimizer, learning-rate schedule, precision, quantization, rank or attention semantics were changed to make this assertion pass. No profiler model run was retried after that assertion. run_v3.py continued only unattempted unprofiled memory stages after the already-captured kernel verification; it stopped on the real2K safety failure. Both instrumentation issues and their source revisions are disclosed as reproducibility limitations.

## Checkpoint recomputation and activation offload

All33 recorded gradient_checkpointing attributes were FALSE after Trainer construction. For each sampled decoder layer0 and31, hooks recorded48 (training=True,grad_enabled=True) forwards for48 training microbatches, plus4 (training=False,grad_enabled=False) validation calls. No extra no-grad training forwards or repeated recomputation calls appeared. Thus effective checkpointing/recomputation was OFF at the measured baseline despite the get_peft_model("unsloth") request. This is stronger runtime evidence than the earlier inconclusive profiler-name search.

The production training config also supplies SFTConfig.gradient_checkpointing=False to avoid double enabling; the precise call that disables model flags was not traced here. The conflicting configuration is a follow-up target, not a proven full lifecycle explanation. We did not enable it mid-run.200 CPU buffers totaling50MiB remained present, exactly matching initial allocation; no positive evidence of active activation offload is established. Lack of effective recomputation leaves retained activations as the leading remaining memory bottleneck after removing math attention. Exact activation-by-layer memory attribution was not measured.

The canonical correction and cuDNN backend are verified, but the established stack is NOT verified to deliver its intended checkpoint/offload optimization. This2K failure does not establish a hardware-wide context limit, and it is not caused by a large profiler capture in the memory run.

## Capacity and document coverage

Largest completed configured context512; largest real backpropagated sequence508. The frontier between508 and2043 was not searched.8K/16K have no pass result. At configured512, the prior CPU corpus audit estimates21400/24235 length-eligible written documents fit (846 blogs,686 LinkedIn,19868 X).2835 exceed512:2620 blogs,123 LinkedIn,92 X. These are length-only corpus estimates, not per-document GPU tests or verified authorship admissions. Canonical tokenization retains the audit's one-BOS lengths. The actual passing train example was508, so claiming all512-length documents individually validated would be incorrect.

Recommendation: no full-corpus or16K fine-tuning yet. Next propose a NEW isolated experiment that resolves the checkpoint enable/disable lifecycle, asserts true intended model/layer flags AFTER trainer setup and immediately before training, and proves recomputation/offload with hooks before another unprofiled cuDNN ladder. Preserve canonical masking and all model/optimizer parameters. Separate a kernel-only profiler check from optimizer-update assertions, or explicitly verify the warmup-aware expected update behavior. Do not alter optimizer/LR to manufacture a change. Longer validation remains1552 tokens under the existing split and would require a disclosed separate long-context validation design for stronger reliability claims.

## Preservation

All305 protected historical files unchanged, including previous failures and the verified cuDNN candidate. Existing instruction-pair adapters and frozen outputs were never written. All outputs/checkpoints here are isolated. No dependency install/upgrade, production script edit, full-corpus fine-tune, deployment or commit occurred. Workers exited; final snapshot1384/16303MiB GPU use and3% utilization, no Python processes observed. Manifest/project checks pass with two existing warnings.
