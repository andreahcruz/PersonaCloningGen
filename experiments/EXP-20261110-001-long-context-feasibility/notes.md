# FT-LCTX-02 — Feasibility rerun: execution failure before training

Status: MEASURED startup telemetry; baseline execution FAIL; training-context feasibility INCONCLUSIVE.

The explicitly approved rerun passed its initial resource and identity preconditions. At CPU preparation approximately 18.73 GiB RAM was available, 1158/16303 MiB device memory was used, and C: had approximately 17.01 GiB free. No Python training/evaluation processes were active. Exact base revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec and all recorded base/tokenizer hashes matched EXP-006 pins. Existing QLoRA configuration was retained.

## Stage outcome

The 512 baseline loaded weights and reached trainer construction, then FAILED before any forward/backward or optimizer step. Windows initialized stdout with cp1252. The worker assigned PYTHONIOENCODING after interpreter startup, which does not change the already-created stream. Unsloth printed its emoji-prefixed padding-free status message and raised UnicodeEncodeError. The harness supervisor also encountered that encoding error when printing the saved failure, after writing the baseline metrics. The final five-stage summary was finalized from those existing records without executing any stage again.

The harness startup encoding is an implementation error, not an OOM, RAM-safety failure, numerical failure or evidence of model infeasibility. No automatic retry was performed. All longer contexts (2048,4096,8192,16384) are unattempted and INCONCLUSIVE. The baseline's actual selected full-document chat length was 508; the tokenizer pipeline was reached but runtime label/gradient/update checks did not run. No synthetic sequence was used.

## Measurements

- Baseline wall time: 19.641 seconds, startup only.
- Peak sampled total device use: 8789 MiB = 8.583 GiB; minimum sampled headroom 7514 MiB = 7.338 GiB.
- Minimum available host RAM: 13149433856 bytes = 12.247 GiB.
- Peak commit: 39928926208 bytes = 37.186 GiB, below 90% of the 75.157 GiB limit.
- Peak page-file use: 872701952 bytes = 0.813 GiB.
- Peak sampled Memory Pages Input/sec: 13797.17 pages/sec. This includes hard-fault reads from mapped files as well as page-file-backed memory; it is not proof of sustained page-file thrashing. The paging-degradation stop did not trigger.
- PyTorch allocated/reserved peaks: unavailable (instrumented optimizer steps never began).
- Training tokens/sec and optimizer-step time: unavailable, not zero.
- Validation, save/reload, adapter gradients/updates, end-of-article supervision and CPU activation-offload runtime evidence: not reached.
- Warm-up versus steady-state: no training steps exist to compare; all measured time is startup.

The existing FA2-broken/Xformers fallback and unsupported expandable_segments warnings appeared as in the reference environment. Installed Unsloth auto-enabled padding-free metadata during trainer initialization; the attempted status print caused the failure. This requires verification against reference behavior before any later capacity claim. No attention backend or training hyperparameter was changed to obtain a pass.

## Coverage and recommendation

No largest verified training sequence length is established by this run. Neither 8K nor 16K was attempted, so neither passed. No trainable complete-document coverage can be assigned from these results.

Existing CPU length audit only: of 24235 length-eligible written documents, 23877 fit 2048, 24198 fit 4096, 24233 fit 8192, and all fit 16384 under that audit's prompt formatting. At 8192, two blogs need special handling; at 16384, none exceeds the audited limit. These are not GPU feasibility measurements or verified authorship admission counts.

Planned real train documents have 508/2043/4071/7305/13494 chat tokens. The actual longest written example (cleaned blog line 2628) is in the existing training partition. Selected train text is repeated 16 times per stage to preserve the fixed accumulation16 during three planned optimizer updates; these are repeated performance probes, not 16 independent articles. Existing validation selection is 509 tokens for baseline and 1552 for larger contexts, so it is not long-context validation at the larger limits.

Recommended next full-document fine-tune context: none yet; defer until a complete feasibility ladder passes. Proposed follow-up is a NEW registered baseline with UTF-8 enabled at interpreter startup for BOTH supervisor and worker (e.g. -X utf8 or inherited PYTHONIOENCODING before Popen), plus a CPU redirected-output smoke before any model load. raw/utf8_diagnostic.json verifies a CPU-only startup-UTF8 print succeeds. No failed stage was restarted and no current/historical runner was rewritten after execution. Continue the approved ladder only in a separately authorized follow-up; keep the same training settings and verify auto-padding-free/attention/masking behavior explicitly.

## Preservation and verification

raw/integrity_after.json verifies all 72 protected files in EXP-007, EXP-010 and EXP-20261109-001 are unchanged. The original resource-safety failure remains intact. New resource boundary and split-hash CPU checks passed before execution. No full-corpus training, deployment, dependency changes or commits occurred. The experiment worker exited; subsequent device snapshot was 1154/16303 MiB used and 1% utilization with no Python processes observed.
