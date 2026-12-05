# EXP-20261110-008 — checkpoint/context GPU retest

## Outcome

The 512-capacity baseline trained on a real 508-token example for three optimizer updates, with active backward recomputation and finite nonzero gradients. The stage is **FAIL: checkpoint serialization harness defect**, not a hardware capacity failure. Checkpoint saving raised `AttributeError: Can't pickle local object 'worker.<locals>.CheckpointConfig'`. Escalation stopped immediately; no failed stage was retried. No 2K, 4K, 8K or 16K training occurred. The corrected checkpoint implementation is now MEASURED to recompute on an actual CUDA model, but the complete training/validation/save/reload acceptance criteria have not passed.

## Gates and unchanged configuration

`raw/preflight.json`: 20,822,056,960 bytes / 19.39 GiB available host RAM, GPU 1368/16303 MiB, 14,183,751,680 bytes free disk, commit 23,037,218,816/80,699,338,752 bytes, no other Python jobs after excluding this preflight's own process ancestry. Windows performance-counter access failed inside the sandbox; an approved read-only execution outside it succeeded. The first process check mistook the preflight's own Windows Python launcher for another job; that record is preserved in `raw/preflight_own_launcher_false_positive.json`. These were preflight instrumentation issues, not GPU stage failures.

The worker rechecked the 16 GiB startup RAM gate and streamed the pinned base/tokenizer file hashes before importing the model stack. Revision remains `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. NF4/BF16 QLoRA, rank16/alpha32, seven projection groups, batch1/accumulation16, AdamW8bit and the original seed/LR schedule are unchanged. Each selected stage dataset and split is an isolated byte-identical copy of EXP-007, with only output/input paths changed in environment files. No original source or split assignments were changed.

## Actual lifecycle and recomputation

`raw/512_lifecycle.json` captured all 33 checkpoint flags: false after loading; true after PEFT; true immediately before Trainer initialization; false at constructor exit because the installed constructor enters inference mode; true after the isolated supported `for_training(True)` restoration. They remain true before/after response-only setup, final trainer preparation, and each training forward/backward.

`config/run.py` copies the EXP-007 candidate and adds supported restoration immediately after Trainer initialization, logging both the original inference transition and the restored state. The process-local SFTConfig subclass supplies True/reentrant settings; the existing installed smart checkpoint function identity is asserted. No new checkpoint wrapper is added to model layers. Production scripts and installed packages are not edited.

For each sampled decoder layer, 0 and 31, `metrics/512.json` records exactly 48 no-grad training forwards and 48 grad-enabled backward recomputations, alternating once per microstep. Two extra no-grad calls per layer are bounded validation. This is actual execution evidence beyond flags and profiler names. Forty-eight finite microstep losses and three pre-optimizer finite/nonzero gradient checks passed; three optimizer-step callbacks completed. Smart offload/double-buffering messages appeared, but CPU transfer volumes and effective offload savings were not measured. Do not equate those messages or buffer allocations with independently quantified offloading.

Actual canonical CUDA batch fingerprints match IDs, labels and attention masks: training508 tokens /437 supervised; validation509 /444 supervised; one BOS at0 and intended terminal EOT. See `raw/512_train_device_batch.json` and `raw/512_validation_device_batch.json`. The installed response-only collator remains non-padding-free despite the stale args flag. No target truncation or masking defect was observed.

The public cuDNN-only SDPA context covers training and validation; math/Flash/efficient alternatives are disabled at each prepared batch, and all original backend flags were restored on exit. No new profiler was run concurrently with this memory test. Prior independent EXP-006 profiling verifies this attention candidate; this run's evidence is forced-backend dispatch guards and successful actual forward/backward, not a fresh operator trace.

## Measured results

| Maximum context / actual train length | Status | Peak sampled total VRAM | Minimum available RAM | Warm supervised tokens/sec | Backward recomputation |
| --- | --- | --- | --- | --- | --- |
| 512 / 508 | FAIL: save harness | 8.907 GiB | 13.434 GiB | 1,022.13 | Yes, sampled layers0/31 |
| 2,048 / not attempted | INCONCLUSIVE | Not measured | Not measured | Not measured | Not tested |
| 4,096 / not attempted | INCONCLUSIVE | Not measured | Not measured | Not measured | Not tested |
| 8,192 / not attempted | INCONCLUSIVE | Not measured | Not measured | Not measured | Not tested |
| 16,384 / not attempted | INCONCLUSIVE | Not measured | Not measured | Not measured | Not tested |

`metrics/report.json` derives these values from raw worker/monitor records without changing their FAIL status. Training/validation peak allocated6.165 GiB, reserved6.609 GiB; sampled dedicated headroom never below7.014 GiB. Monitor interval approximately0.5s; device-wide peak is sampled, not an instantaneous maximum. Peak commit37.034 GiB of75.157 GiB limit; page-file use0.717 GiB; max Pages Input/sec67.74, with no sustained-paging safety stop. The stage lasted45.047s including model startup/setup/training/validation/save failure.

Optimizer-step durations: 8.617s cold, then6.838s and6.843s warm. Warm mean6.8406s; throughput is 16*437 supervised tokens per update aggregated over the two warm steps, 1022.13 supervised tokens/sec. All checks and diagnostic I/O are included. Sixteen repeated copies of one real train document per accumulation cycle are not sixteen independent examples. These short repeated-document results are not full-corpus throughput or reliability measurements.

Prior EXP-006 disabled-checkpoint baseline peak allocated7.835 GiB versus6.165 here, a descriptive reduction of1.671 GiB. Prior warm mean4.719s and1481.62 tokens/sec versus6.841s and1022.13 here. Separate short processes and extra lifecycle observation prevent treating this as a controlled attribution or estimating larger-context speedups. Checkpointing reduces the observed allocation while adding recomputation overhead; the longer-context frontier remains untested.

## Validation, updates, and incomplete checkpoint

Bounded validation completed with saved `eval_loss`2.5417423248291016 and blog loss2.5417420864105225, in `stages/512/adapter_best_metrics/*/step-3/best_metric.json`. Checkpoint-3 contains a saved adapter and tokenizer, but `training_args.bin` is a failed partial file. There is no verified complete checkpoint/reload result, and these partial artifacts must not be treated as a resumable checkpoint or deployed.

The normal direct before/after adapter tensor assertion follows `ft.main()` and was not reached because the save exception occurred inside training. A separate read-only CPU inspection (`raw/saved_adapter_cpu_inspection.json`) found all224 saved LoRA B matrices finite and nonzero with `init_lora_weights=True`, whose installed PEFT default initializes B to zero. This supports actual parameter updates relative to configured initialization; it does not replace the unreached direct tensor-delta guard or full reload test. No new inference or model reload was performed to fill missing work.

## Failure cause and next step

The EXP-007 implementation defines `CheckpointConfig` inside `worker()`. Transformers saves its argument object with `torch.save(self.args, training_args.bin)`, which cannot pickle that local class. CPU lifecycle and collation tests did not cover argument serialization. `raw/serialization_cpu_diagnostic.json` reproduces the exact local-class pickling mechanism using a CPU dataclass; an original top-level class round-trip succeeds. It is not an actual SFTConfig round-trip test.

The smallest proposed repair is to retain the original installed SFTConfig class and apply the checkpoint policy to the filtered constructor keyword dictionary. That preserves serialization identity and avoids the local subclass. This repair is PROPOSED ONLY: the executed worker remains unchanged, and no configuration or resource settings were altered to force a pass. Add CPU serialization coverage using actual training arguments before another freshly registered GPU experiment. Then repeat512 and require direct adapter-change, complete save/reload, canonical batch and recomputation checks before escalating. No full-corpus training is recommended yet.

## Capacity, coverage, preservation

The largest previously fully verified real training sequence remains508 tokens at configured512 in EXP-006. This run establishes checkpointed forward/backward/updates at508, but no fully passing stage under the new checkpointing configuration. It does not establish a 512-token arbitrary-example hardware limit; neither8K nor16K has been tested with restored checkpointing.

The registered EXP-20261108-011 corpus length audit estimates21,400/24,235 eligible written documents (88.30%) fit a512-token configured capacity, leaving2,835 longer documents:2,620 blogs,123 LinkedIn,92 X. Fitting counts are846 blogs,686 LinkedIn,19,868 X. These are prior length-only corpus estimates with authorship caveats, not training-partition counts or individual GPU verification. No new coverage increase is established.

All514 protected historical files remain unchanged (`raw/integrity_after.json`), including EXP-007 and instruction-pair adapters/results. The worker exited; `raw/final_processes.json` records no other Python jobs and device use returned to approximately1.3 GiB. No package installation, production code edit, full-corpus training, deployment or commit occurred. Partial artifacts and every failure record are retained in this new experiment.

## Project checks

Manifest validation passes with zero errors or warnings. Project-state validation passes with zero errors and the two pre-existing historical unregistered-experiment warnings. Logs are raw/manifest_check.log and raw/project_check.log. No task or experiment is labeled a passing GPU feasibility result merely because administrative checks passed.
