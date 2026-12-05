# FT-LCTX-04 — Canonical long-context feasibility decision

EXP-20261110-004-canonical-long-context-feasibility. Canonical integration VERIFIED on CUDA batches. Baseline PASS; 2048 stage FAIL (CUDA OOM and GPU safety margin); escalation stopped. No full training.

## Execution and correctness

User explicitly approved canonical-chat.v1 for this isolated run. config/integration.py renders no new prompts: it tokenizes the already-rendered exact Llama chat with add_special_tokens=False, rejects over-capacity inputs, and supplies input_ids to the existing trainer's pretokenized branch. Only tensor columns enter collation; source identities and ownership remain in config dataset/split/selections. All historical training files, adapters, evaluations and failed attempts are preserved.

Ten integrated CPU fixture checks passed across all real train/validation selections, including intentional first-target-mask and capacity violations. The existing 41 CPU contract/evaluator/judge tests passed. Pins matched before execution and about18.33 GiB RAM was available at preparation; no Python training/evaluation jobs were active. UTF-8 was inherited before supervisor and worker startup.

Actual training and validation batches were moved through Trainer._prepare_inputs to cuda:0, then compared strictly against canonical reference IDs, labels, masks and capacity BEFORE model forward/optimizer updates. Full diagnostic arrays and hashes are in raw/512_train_device_batch.json and raw/512_validation_device_batch.json; metadata fingerprints are also in metrics/512.json. The 2048 train batch likewise passed before its first forward. Every verified batch has exactly one BOS at index0, full target preservation, correct assistant-only labels, first-target causal-shift coverage and terminal EOT supervision. Reference and actual CUDA IDs match with no ignored differences. Baseline508 tokens/437 supervised; validation509/444. The failing longer train batch2043/1976 also matches canonical data. Thus the duplicate-BOS defect is resolved in actual GPU batches, not just CPU reproduction.

The final collator is ordinary Seq2Seq despite args.padding_free=True, because installed response-only masking replaces the initially enabled padding-free collator. Actual masks are all ones for these single-document batches. No documents are packed together. No library, model or attention backend was patched. This is the established final collation behavior, not a deliberate disabling change.

## Stage results

512 configured context (508 actual train tokens): PASS. Three real optimizer updates with accumulation16, 48 finite microstep losses, three finite nonzero adapter-gradient checks, and a representative trainable LoRA B tensor changed. Adapter save/reload succeeded with exactly equal bounded validation loss2.5397145748138428. Tokenizer vocabulary reload matches. Optimizer state tensors were on cuda:0. Baseline total wall time52.14sec includes loading/setup, profiling, validation and saves.

2048 configured context (2043 actual train tokens): FAIL. Canonical batch validation passed, but first profiled training forward ran out of CUDA memory in scaled_dot_product_attention; zero complete microsteps/optimizer updates. Error requested510MiB, reported13.41GiB PyTorch allocated,53.67MiB reserved-but-unallocated, and828.25MiB device free. Periodic supervisor also observed only1180MiB GPU headroom, below1536MiB, and recorded the safety-floor stop. OOM and safety breach happened within the same failed stage; periodic sampling cannot prevent instantaneous allocation jumps. No restart or configuration change occurred.

4096,8192,16384: INCONCLUSIVE/not attempted after the2048 stop. Actual13494-token longest train document was selected for16K but not executed. No synthetic stress sequence was used.

## Memory, timing and paging

Baseline PyTorch peak allocated9.394GiB, reserved9.656GiB. Peak sampled total device use11.300GiB; minimum sampled GPU headroom4.621GiB. Minimum host available RAM12.817GiB; peak commit36.918GiB (limit75.157GiB), peak reported page-file use0.747GiB. Cold/profiled first optimizer step18.816sec. Later steps5.443 and5.175sec: mean5.309sec and aggregate1317.05 SUPERVISED target tokens/sec (16*437 targets/update). Processed-token rates are separately retained; they are not target-token rates. These timings include correctness instrumentation and use one representative document repeated16 times per update, not16 independent articles or a full-corpus throughput measurement. Three steps constitute bounded feasibility only, not long-run stability validation.

2048 peak sampled device use14.769GiB; minimum available RAM11.475GiB; peak commit38.745GiB; page-file use0.747GiB. Exact maximum CUDA allocated/reserved counters for the failed stage were not captured because no step completed; the OOM allocation snapshot is evidence, not an exact peak. No throughput or optimizer-step duration is available for that stage.

PDH Memory Pages Input/sec peaked46931.53 during baseline and12230.64 during2048 startup. These readings include mapped-file hard faults and are not proof of page-file thrashing. No sustained paging-degradation or RAM/commit threshold stop occurred. Periodic device snapshots are not continuous process-specific peaks.

## Attention and checkpointing bottlenecks

First baseline microbatch was profiled with CPU/CUDA activities. raw/512_profile_operators.json contains aten::scaled_dot_product_attention and aten::_scaled_dot_product_attention_math plus CUDA kernels. The effective path is math SDPA, not FlashAttention or memory-efficient Xformers. raw/attention_source_identity.json records the installed dispatcher source: Xformers is explicitly disabled on compute capability major>=12 (RTX5070Ti sm120), even though the startup banner says Xformers is installed. FA2 is unavailable. Runtime dispatcher selects sdpa; the2048 traceback fails at that exact SDPA call. This corrects the earlier assumption that an installed Xformers package meant its kernels were executing.

Math SDPA attention intermediates are the confirmed memory bottleneck. The configured85% allocator cap also appears in the OOM message; increasing it would violate the experiment's unchanged-configuration rule and still requires dedicated headroom. No allocator/backend/optimizer/rank/precision changes were made. expandable_segments remains unsupported on Windows.

Unsloth checkpointing was requested exactly as in the established stack. The first-microbatch profile contains no named checkpoint/recompute events.200 pinned CPU buffers totaling50MiB were present after baseline, but source inspection shows those buffers are preallocated; this does not prove active offloading or transfer volume. Effective recomputation/offloading is NOT independently verified and must be instrumented in any follow-up. Do not claim that this run established a fully functioning long-context checkpoint/offload optimization stack.

The failed stage's first forward was profiled, so profiler overhead cannot be cleanly separated from that OOM. No unprofiled retry was performed. This result bounds the tested installed execution path; it does not prove a hardware-wide impossibility at2K under other explicitly approved optimizations.

## Capacity, coverage and next experiment

Largest successful configured capacity512; largest real training sequence verified508 tokens. The capacity frontier between508 and2043 was not searched.8K and16K did not pass and were not attempted. All long-stage validation selections are1552 tokens, so even a later larger-context pass would need that validation-length limitation disclosed.

Prior CPU audit estimates21400/24235 length-eligible written documents fit512:846 blogs,686 LinkedIn posts,19868 X posts.2835 exceed512 (2620 blogs,123 LinkedIn,92 X) and would require other handling. This is a length-only estimate at the successful configured ceiling, not a test of every document nor an authorship-admission certification; the longest actual passing train sequence here was508. Blog bylines remain unverified. At this point, complete-article training up to13494 is NOT established.

Recommendation: do NOT begin a full-document fine-tune at16K or settle for newly fragmenting the corpus at512. Propose a separate bounded backend/checkpointing diagnostic experiment, preserving canonical correctness. First verify actual layer checkpoint flags/recomputation and whether a supported memory-efficient SDPA kernel can execute causal Llama GQA on this exact sm120/Windows stack with the existing labels/masks. CPU and one-step kernel tests should precede another context ladder. Any backend/package/attention-mask/checkpointing changes require explicit review and approval; none were attempted here. If the installed environment cannot supply a supported efficient path, evaluate a separately approved compatible environment or higher-memory GPU before full-document training. Preserve all source text meanwhile.

## Registration and integrity

metrics/summary.json is the per-stage record; metrics/decision.json contains compact derived values. raw/integrity_after.json verifies all175 protected files across EXP-007/010, failed feasibility attempts and CPU audit unchanged. Model-adapter output belongs only to this experiment and is not deployed. No full-corpus fine-tuning, dependency upgrades or commits occurred. Worker/supervisor exited; post-run GPU snapshot was1280/16303MiB and0% utilization with no Python process observed. Manifest and project checks pass with two known historical warnings.
