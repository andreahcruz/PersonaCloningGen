# Pilot loader investigation — PASS on one approved retry

EXP-20261111-003-pilot-loader-investigation, linked to EXP011 / FT-EVAL-CAL-01 and the failed EXP-20261111-002 qualification.

**The explicitly approved minimal pilot retry passed.** The loader reached inference readiness and completed the original resource_short probe safely. The prior failed attempt remains unchanged. No evaluation cell, judge calibration, scoring or training was run. All further GPU work stops here as instructed.

## Confirmed root-cause findings

The large overhead occurs during adapter loading and is predominantly **reserved CUDA cache, not live adapter tensors**:

- Before attachment:5.354GiB allocated,5.375GiB reserved.
- After attachment:5.432GiB allocated,10.797GiB reserved.
- Live allocation increases by80MiB, matching the stored adapter. Reserved memory increases by5.422GiB, leaving5.365GiB reserved but unused.
- The loading peak allocated counter reaches10.698GiB, demonstrating a large temporary allocation.
- All291base parameters retain their class/dtype/device/shape/numel metadata after normalizing PEFT wrapper names.224packed uint8 Params4bit tensors remain, and448BF16adapter parameters are added. The model remains marked4-bit. These are structural metadata checks, not tensor-value hashes.
- Activation and inference-readiness snapshots show no further comparable memory increase. No optimizer, merge, explicit base clone or full-model FP32 conversion exists in this harness.

The **strongly supported mechanism** is the installed Transformers whole-model allocator warm-up inside adapter loading. integrations/peft.py passes the full model's named parameters into _load_pretrained_model; modeling_utils.py:4212 calls caching_allocator_warmup for accelerator placement. The helper can reserve a model-sized temporary block. Adapter-only BF16-to-FP32 casting cannot explain this scale; it would add approximately80MiB for these weights.

CPU execution of the installed arithmetic with checkpoint metadata predicted approximately5.22GiB temporary allocation under a simulated cache state. Replaying it with the actual captured parameter metadata and measured pre-attachment unused reserve predicts5,653,087,232bytes; the observed transient above post-load live allocation is5,653,921,792bytes, differing by less than1MiB. This corroborates the mechanism closely.

**Remaining uncertainty:** no function-level GPU profiler/call trace was captured. The source path, stage-local cache growth and matching arithmetic strongly implicate warm-up; the exact originating allocation was not directly traced. The snapshot's hf_device_map default is None, which does not distinguish an absent attribute from a present None; the loader has a self.device fallback for an absent attribute. No library warm-up was disabled, monkeypatched or optimized. Parameter-value equality before/after was not independently checked by copying CUDA tensors; pinned on-disk model/adapter identities and historical artifacts are verified separately.

## Baseline comparison and headroom

- Previous base qualification: desktop2,932MiB; peak9,030MiB.
- Previous failed pilot: desktop3,754MiB; peak15,045MiB; minimum headroom1,258MiB, below the1,536MiB floor.
- After user-confirmed desktop cleanup: initial preflight1,971MiB. Immediately before the approved retry: **2,044MiB**.
- Approved retry: device peak **13,363MiB (13.05GiB)**; minimum headroom **2,940MiB (2.87GiB)**. This exceeds the required floor by1,404MiB.

The desktop baseline decreased by1,710MiB relative to the failed pilot; observed peak decreased by1,682MiB. The loading increment was11,319MiB versus11,291MiB previously, a28MiB difference. This controlled observation supports desktop VRAM reduction as sufficient for this retry. It does not guarantee future allocator/cache behavior or a longer workload's peak.

Before execution, a conditional historical-increment projection required at least1,536MiB headroom plus512MiB planning margin. The actual fresh preflight passed that planning check and every existing operational gate. No threshold was weakened or increased to force a pass. The separate experimental10GiB startup policy remained unchanged; the actual retry also met the older12GiB gate.

## Loading lifecycle and resource observations

- Actual interpreter PID17912, launcher47008; the unchanged tree-aware guard tracked descendants and creation times.
- Preflight available RAM **14.82GiB**; sampled minimum **8.76GiB**, above the4GiB floor.
- Sampled actual-interpreter private-commit peak **15.02GiB**, working-set peak **5.22GiB**. Private commit is not resident physical RAM; these values must not be added or equated to available-memory loss.
- Maximum system commit **58.2%**, below90%.
- Minimum free disk **6.39GiB**, above the4GiB floor plus512MiB reserve.
- Loading showed transient Pages Input/sec spikes, maximum approximately435,920pages/s. This includes file-backed hard-fault reads, not only pagefile thrashing. The configured sustained-paging rule was unchanged; this36second job does not establish steady-state behavior beyond the120second warm-up window.
- Loader reached after_base, after_adapter, after_set_adapter and inference_ready phases.
- The single unchanged probe used seed298 and192-token allowance; it generated **142new tokens** in6.27seconds and ended on its terminal token, not the cap. This is resource qualification, not quality evidence.
- Worker exit code0, no monitor stop; job36.1seconds excluding the separate recovery observation.
- Fifteen seconds after exit: device use **2,020MiB**, close to2,044MiB baseline; available RAM **14.81GiB**. The model was cleaned up and its process tree exited. A final read-only process check verifies no remaining owned model worker or loaded judge.

No unrelated application was terminated and no Windows paging setting, dependency, model/adapter weight, quantization, precision, optimizer, prompt, seed, budget or dataset was changed. New code only adds stage metadata/counters around unchanged model and generation calls. No profiler or CPU tensor copies were used.

## Scope, limitations and next action

This is **PASS for one loading lifecycle and one short probe at the recorded reduced desktop baseline**. It is not qualification of all48pilot fixed-budget responses,12pilot completion responses, prolonged residency,3072-token outputs, or Qwen judging. The original failed qualification remains FAIL under its original baseline. There is no inference about persona improvement, regression or equivalence.

EXP011 still has48completed base fixed responses,72missing generation cells,0matched model pairs and unmeasured v2 judge calibration. Frozen prompts, seeds and all historical results remain intact. Stop after this report; evaluation, judging and scoring require further instruction.

For future work, retain the tree-aware guard and fresh predictive/operational preflight under low desktop VRAM use. The initial warm-up transient still needs headroom: trimming unused cache after attachment could reduce steady residency but would not prevent an earlier loading peak. Any alternative loading or cache-management optimization should be separately versioned and tested; none was applied here. A short successful probe should not be treated as approval or proof for the full evaluation.

## Evidence

- raw/retry_approval.json: explicit approval for exactly one minimal retry.
- raw/report_before_retry.md: preserved CPU/preflight assessment before approval/execution.
- raw/current_preflight.json and metrics/preflight_comparison.json: user-confirmed cleanup baseline and conditional projection.
- raw/jobs/pilot_retry01/: fresh admission, stage CUDA/model metadata, actual process-tree samples, worker log, status and recovery.
- raw/retry_outputs/resource_short.json: the only new qualification response.
- metrics/retry_result.json: measured results and live-metadata CPU replay.
- metrics/cpu_allocator_trace.json and raw/installed_source_identities.json: no-GPU source investigation.
- CPU logs:5trace checks,6retry identity/safety checks and5existing tree-guard checks passed.
- metrics/preservation.json; raw/final_process_check.json; raw/manifest_check.json; raw/project_check.json: final integrity and cleanup checks.

No commit, deployment, dependency installation or additional training occurred.
