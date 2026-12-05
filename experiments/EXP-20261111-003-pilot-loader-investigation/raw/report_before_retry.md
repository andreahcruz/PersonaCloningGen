# Pilot loader investigation — EXP011 / FT-EVAL-CAL-01

Experiment: EXP-20261111-003-pilot-loader-investigation. Phase1 CPU investigation and phase2 post-desktop-cleanup preflight are complete. **No model has been loaded in this run.** A one-probe retry is prepared and CPU-tested but awaits explicit approval; it has no PASS/FAIL qualification result yet.

## Confirmed findings

- The old device peaks differ by6,015MiB: base9,030 versus pilot15,045. Their desktop baselines differ by822MiB:2,932 versus3,754. Subtracting the respective baselines leaves6,098 versus11,291MiB of loading/workload increment, a5,193MiB difference. Device-wide telemetry cannot attribute every byte to the model.
- Base and pilot use the same pinned base, explicit NF4/double quantization and BF16 compute. The pilot branch additionally calls `load_adapter(...,adapter_name='evaluation')` then `set_adapter('evaluation')`. It has no explicit full-model clone, merge or conversion to FP32. No optimizer or training is created. Adapter storage is80MiB BF16,448tensors; adapter-only FP32 upcasting would roughly double this storage, not explain a multi-GiB gap alone.
- Installed Unsloth source honors the supplied4-bit configuration and derives the base dtype from BF16 compute when dtype is unspecified. Its inference-mode helper changes training/checkpointing/padding flags; the inspected helper does not cast the full model to another dtype.
- Installed Transformers `integrations/peft.py` injects adapters and uses the existing `hf_device_map`. It then calls `_load_pretrained_model` with `expected_keys=[n for n,_ in self.named_parameters()]` — the full model's parameter list. `modeling_utils.py:4212` calls `caching_allocator_warmup` using that expanded map. The warm-up counts the mapped tensors and issues a temporary `torch.empty` allocation to prime the CUDA cache. This is additional loading work absent from the base-only branch's second stage.
- The failed worker had no `after_load` phase; the log completed adapter-weight progress before the guard stopped its owned process tree. No generation completed. Prior phase data did not separate CUDA allocated versus reserved memory around adapter attachment, so it cannot prove the transient's exact source.

## Leading hypothesis and CPU reproduction scope

**Whole-model allocator warm-up during adapter attachment is the leading explanation for much of the extra GPU reservation.** This is supported by the installed call path and the matching allocation scale, but remains a runtime hypothesis, not a confirmed historical GPU trace.

`config/cpu_trace.py` extracts the installed arithmetic functions with AST and executes them against fake devices and checkpoint-storage metadata. It imports no torch, loads no model and allocates no tensor. With the291base parameter entries plus448adapter entries, the metadata total is5,675,425,792bytes. With an explicitly simulated64MiB unused cache, the installed arithmetic requests5,608,316,928bytes, approximately5.22GiB, of temporary allocation. The80MiB adapter-only counterfactual requests no additional warm-up allocation in that same simulated cache state. These are CPU simulation results, not measured CUDA allocations; live parameter devices, dtype details, cache fragmentation and unused-reserved bytes could differ.

Other hypotheses include transient adapter injection/casting copies, caching/fragmentation differences, and desktop allocation variation. The higher desktop baseline explains822MiB of the peak difference but not the full6,015MiB. No evidence currently establishes full-base dequantization or a duplicate model in the harness. The allocator code can change its allocation with free/unused cache, so reducing desktop use is not guaranteed to reduce the peak one-for-one. No library warm-up was disabled or patched.

## New baseline and conditional safety estimate

After the user confirmed manually closing unnecessary GPU applications:

- Device use: **1,971MiB**, down1,783MiB from the failed pilot baseline; device total16,303MiB.
- Available host RAM: **14.23GiB**; system commit approximately38.8%.
- Free disk: **6.40GiB**, above the4GiB floor plus512MiB reserve.
- Paging snapshot approximately4.83pages/s; no conflicting model/Python worker or loaded Ollama model was found. Ordinary desktop GPU processes remain recorded, not terminated.
- The unchanged experimental pilot admission policy passes. Host RAM also exceeds the older12GiB startup gate.

If the historical11,291MiB loading increment repeated, the new peak would be **13,262MiB**, leaving **3,041MiB** headroom. That is1,505MiB above the mandatory1,536MiB floor and also satisfies a separate512MiB planning margin. This conditional estimate makes a monitored retry technically reasonable, not guaranteed safe. A fresh preflight immediately before any authorized retry must satisfy the same projection margin and all existing operational gates.

## Prepared minimal retry and authorization

The proposed attempt uses the same tree-aware supervisor and unchanged pilot loader, adapter, quantization, dtype and generation arguments. It runs only the original `resource_short` probe: seed298, maximum192new tokens, temperature0.7,top_p0.9,repetition penalty1.15. It does not execute evaluation prompts, judge calibration, scoring or training. New evidence goes only into this registered run.

New lightweight snapshots surround base loading, adapter attachment, adapter activation and inference readiness. They record actual-interpreter/descendant memory, model parameter dtype/class/device metadata, and PyTorch allocated/reserved counters and peaks. No tensor values are copied to CPU and no profiler or alternate attention backend is introduced. The unchanged guard immediately stops only the owned tree on4GiB RAM,1,536MiB GPU-headroom,commit<90%,disk,paging or timeout violations; it records15second recovery. No failed attempt is retried automatically.

Five CPU allocator/preservation checks, six retry-identity/safety checks and the existing five tree-aware guard tests passed. Model construction/attachment/generation calls are AST-matched to the previous implementation; instrumentation does not change their arguments. All installed-library source identities are recorded. Existing guard and failed-attempt files remain unchanged.

The previous execution instruction required stopping after a failed controlled test and forbade automatic retry. This request explicitly conditions another load on existing authorization and asks for approval if that does not cover a retry. I therefore treat renewed execution approval as required. The concrete command and scope are frozen in `config/retry_plan.json`; nothing is launched on a timeout or an unanswered approval request.

## Current result and next step

- Root cause: installed warm-up behavior confirmed; its role in the historical GPU peak remains a leading hypothesis.
- Reduced-baseline retry: technically justified under the conditional projection and unchanged monitored limits.
- Loading lifecycle, new peak VRAM/minimum headroom and new RAM/commit/paging/recovery results: **not measured; retry not run**.
- Existing qualification remains FAIL; it is not reinterpreted as a pass.
- EXP011 coverage remains48completed base fixed cells,72missing cells,0paired comparisons. No quality conclusion follows.

Next action is explicit approval for one minimal retry. Stop after that attempt's report even if it passes; do not proceed to missing evaluation, judge calibration or scoring.

Evidence: `metrics/cpu_allocator_trace.json`, `metrics/preflight_comparison.json`, `raw/current_preflight.json`, `raw/installed_source_identities.json`, CPU test logs and `config/retry_plan.json`. Preservation and project-check records are stored separately under `metrics/` and `raw/`.
