# EXP011 — Lower-RAM qualification and remaining evaluation blockers

Registered resource experiment: `EXP-20261111-002-generation-ram-qualification`, linked to EXP011 and its EXP-20261111-001 continuation. Task: FT-EVAL-CAL-01.

**Result: base qualification PASS; separate pilot qualification FAIL on GPU headroom. Further GPU work stopped.** The failed pilot attempt was not retried. No frozen evaluation prompt, seed, budget, adapter, dataset, completed response or historical result was modified. Three new base resource-only responses were produced; they are not evaluation cells or quality evidence.

## Resource results

Base, unchanged pinned model with no adapter:

- Available RAM immediately before loading: **11.32 GiB**; preflight11.36GiB.
- Maximum observed available-RAM drop during loading: **5.83 GiB**; minimum available RAM **5.49 GiB**.
- Sampled actual-interpreter private-commit peak **9.87 GiB**, working-set peak **2.52 GiB**.
- Device VRAM peak **9,030 MiB (8.82 GiB)**; minimum GPU headroom **7,273 MiB**.
- Maximum system commit **61.4%**; minimum disk **6.45 GiB**.
- Three resource-only requests completed at budgets192/384/1536; actual new-token counts166/372/722. Total job93.8seconds. The1536limit was not fully exercised.
- Fifteen seconds after exit: available RAM **11.47 GiB**, device use **2,971 MiB**, close to its2,932MiB baseline.

Pilot, separately qualified after reviewing its prior successful EXP010 generation and80MiB BF16 adapter-tensor profile:

- Available RAM immediately before loading: **10.70 GiB**; preflight10.72GiB.
- Maximum observed available-RAM drop before the stop: **5.85 GiB**; minimum available RAM **4.85 GiB**.
- Sampled actual-interpreter private-commit peak **13.89 GiB**, working-set peak **5.48 GiB**.
- Device VRAM reached **15,045 MiB (14.69 GiB)**, leaving **1,258 MiB (1.23 GiB)** headroom, below the required1,536MiB.
- Maximum commit **63.9%**; disk minimum **6.45 GiB**. Host RAM, commit and disk limits did not cause the stop.
- The owned process tree was stopped after24.4seconds during the loading lifecycle, after adapter-weight progress but before a completed `after_load` phase. **Zero pilot requests completed.** This is a safety FAIL, not a timeout or proof of hardware infeasibility.
- Fifteen seconds after exit: available RAM **10.87 GiB**, device use **3,725 MiB**, close to its3,754MiB baseline.

The device figures include desktop GPU use; they are not per-model-only measurements. The pilot's higher loading demand is confirmed, but the underlying allocation mechanism is not. Possible transient loader/copy/dtype behavior and changing desktop usage require a separate investigation; no cause is asserted and no optimizer, precision, quantization, model or adapter configuration was changed to force a pass. No extra profiling/model reload was launched after the failure.

## Policy interpretation

Both attempts used separate, explicit10GiB generation-only experimental startup policies. The original12GiB policy remains unchanged. A gate value is an admission rule: neither attempt started at exactly10GiB, so these results do not prove an exact10GiB minimum.

For the **bounded base envelope actually tested**, a provisional **11GiB** startup recommendation is supported more directly than a universal10GiB rule: observed loading demand5.83GiB plus the4GiB runtime floor leaves roughly1GiB margin at11GiB. This is an engineering margin based on a system-wide observation, not a guaranteed model-memory bound. Previous longer48-cell base execution had a larger available-RAM drop; this short test does not qualify arbitrary long residency,16K contexts or3072-token outputs. Continuous monitoring and the existing stop rules remain necessary.

For the **pilot**, do not adopt a lower threshold or resume generation until the loading/VRAM failure is understood or separately qualified under safe conditions. More available host RAM alone does not fix the measured GPU-headroom violation. For the **judge**, retain12GiB: the generation tests do not qualify Qwen2.5:14B. Training gates remain unchanged. No policy was silently generalized across these workloads.

## Monitoring and process lifetime

All4GiB runtime-RAM,1.5GiB GPU-headroom,commit<90%,disk-reserve,paging and30minute job-timeout rules were retained. No user application was closed and no pagefile setting changed. Windows `Pages Input/sec` showed loading spikes (base maximum approximately403,282pages/s; pilot28,564pages/s). This includes file-backed hard faults, not only pagefile reads. The unchanged sustained-paging rule applies after120seconds with low GPU use; these shorter jobs therefore do not establish steady-state paging tolerance.

Windows virtual-environment Python launches a separate real interpreter. The base supervisor initially sampled the launcher PID, while phase files and desktop snapshots captured the actual model PID; the reported process peaks use the actual interpreter. No base safety limit was crossed. Before the pilot attempt, a versioned guard added descendant tracking, actual-process memory accounting, and creation-time checks against PID reuse. Its safety stop terminated only the owned tree and post-exit telemetry confirms resource release. Five CPU checks cover scope, descendant stopping and PID-reuse exclusion, in addition to eight base-qualification checks. Future runs should use this tree-aware supervisor.

Available-RAM drops also include desktop/cache variation. Private commit is not resident physical memory, and shared working sets must not be summed as unique RAM. Observed recovery does not imply all process caches return immediately. Raw phase, process, paging and0/1/3/5/10/15second recovery records are preserved under `raw/jobs/`.

## Evaluation status and decision

- Fixed-budget base: **48/48 preserved**; none regenerated.
- Fixed-budget pilot: **0/48**.
- Completion-aware base/pilot: **0/12 each**.
- Total frozen evaluation coverage: **48/120**,72missing,0matched pairs. Resource-only prompts are excluded from these counts.
- v2 judge contract remains implemented and CPU-tested in EXP-20261111-001. **No new judge calibration or scoring was run after the pilot qualification failed**, as required by the stop condition. Original controls, thresholds and old failed-calibration evidence remain intact.

Style, coherence/organization, instruction adherence, factual support and fixed-versus-completion-aware model effects have no new paired estimates or confidence intervals. Word-range/repetition/terminal diagnostics and representative base-only examples remain available in the original EXP011 report; they are not a matched model comparison. There is no evidence here of improvement, regression or equivalence. No score was inferred from missing data or resource-only outputs.

The original style length-control confound and independently reviewed replacement proposal remain documented in the continuation. Its threshold was not relaxed. Independent human validation is still unavailable. Structured-output compatibility and semantic control performance against the pinned Qwen judge remain pending.

**Next step: diagnose the pilot adapter-loading VRAM transient in a separately approved bounded investigation, then resume the frozen missing cells with the appropriate qualified guard.** After that, complete v2 calibration and score only passing channels, retaining family clustering and nested completion modes. Retain the independent-topic persona objective; no scaling or additional training is justified by the current unpaired evidence.

## Evidence and preservation

- `metrics/qualification.json`: measured results and scope.
- `raw/jobs/qualification/`: successful base attempt, real-PID phase snapshots and recovery.
- `raw/jobs/pilot_qualification/`: failed pilot attempt, owned-tree memory samples and recovery.
- `raw/pilot_profile_review.json`, `raw/pilot_code_identity.json`: prospective profile review and isolated code identities.
- `config/resource_policy.json`, `config/pilot_resource_policy.json`: separate experimental policies; no historical-policy overwrite.
- `raw/outputs/`: three resource-only base responses; `raw/pilot_outputs/` has no successful response.
- `metrics/preservation.json`, `raw/final_process_check.json`: preservation and cleanup checks.
- `raw/manifest_check.json`, `raw/project_check.json`: project verification.

No commit, deployment, installation, full-corpus training or adapter modification occurred.
