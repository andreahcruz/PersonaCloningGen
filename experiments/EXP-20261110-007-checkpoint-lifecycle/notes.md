# Checkpoint lifecycle diagnosis — EXP-20261110-007

## Outcome and execution boundary

CPU diagnosis and isolated candidate implementation: TESTED within the limited CPU scope below. Actual model checkpoint restoration, GPU savings, offloading, and context retests: NOT MEASURED. The initial resource gate failed: 16,243,916 KiB / 15.4914 GiB available RAM, below 16 GiB. No model loading, CUDA training, inference, optimizer updates, or profiling occurred in this experiment. No unrelated process was terminated. `raw/preflight.json` records the gate, no Python jobs, GPU 1418/16303 MiB, and 14,402,760,704 bytes disk free. This is a resource-blocked experiment, not a GPU feasibility failure.

## Cause and lifecycle evidence

The shared harness supplies `SFTConfig.gradient_checkpointing=False` (`host_finetune/finetune.py:443`), despite earlier PEFT attachment requesting `use_gradient_checkpointing="unsloth"`. The installed generated trainer explicitly passes the argument back to `model.for_training` during construction at lines 1574 and 1629 of `unsloth_compiled_cache/UnslothSFTTrainer.py`. This overwrites existing model/module checkpoint flags. Its post-super constructor call at line 1645 invokes `model.for_inference`, deliberately clearing flags again. The train-entry wrapper `prepare_for_training_mode` reads the same false argument and re-enters training with checkpointing disabled. Thus constructor inference mode alone is not the defect: the false train-entry setting prevents restoration.

Installed `FastLlamaModel.for_training` and `for_inference` explicitly traverse model modules and overwrite the flags (`host_finetune/.venv/Lib/site-packages/unsloth/models/llama.py:3544,3585`). CPU fixtures execute those exact extracted functions and the exact constructor mode statements, then the exact installed train-entry wrapper. With the legacy false argument, flags remain false inside training; with the candidate true argument, they remain true inside training. Constructor inference mode occurs in both cases.

This confirms the disabling mechanism from executable installed source and a CPU reproduction. It is not a complete replay of the prior GPU worker: actual loading, PEFT attachment, full SFTTrainer construction, response masking, and backward lifecycle snapshots were not captured anew. The initial post-PEFT fixture state is synthetic. The earlier EXP-006 runtime evidence remains the independent observation of 33 false flags and no recomputation.

## Narrow isolated correction

Only this run's `config/` is changed. `checkpoint_policy.py` supplies `gradient_checkpointing=True` and explicit `gradient_checkpointing_kwargs={"use_reentrant": True}`; it restores training mode through the installed supported `model.for_training` after final response-only setup. `run.py` integrates that policy through a process-local SFTConfig subclass preserving the original constructor signature. It retains the existing `get_peft_model(... use_gradient_checkpointing="unsloth")` path. There is no added checkpoint wrapper around model layers, no package modification, and no production harness edit.

The installed smart patch sets `transformers.modeling_utils.checkpoint` to `unsloth_checkpoint`; the candidate asserts that identity before training. Calling `prepare_model_for_training(... True)` directly was deliberately avoided: its installed implementation unpatches smart checkpointing for non-`"unsloth"` values. Transformers' supported enabling path supplies the explicit reentrant setting to the installed function. The installed Llama model loop excludes `GradientCheckpointingLayer` from its outer checkpoint call, preventing a second wrapper around those HF layers. Actual runtime function identities, layer types and behavior still require verification.

The worker records lifecycle flags after loading and PEFT, before/after trainer initialization, before/after response masking, final restoration, immediately before forward, and after backward. Hooks on decoder layers 0 and 31 require exactly one no-grad forward and one grad-enabled recomputation per training microbatch, rejecting missing or duplicate recomputation. The first backward must satisfy this before any optimizer update is accepted. Existing finite-gradient, adapter-change, canonical IDs/labels/masks, validation, save/reload, resource and cuDNN-only guards remain. The ladder includes the 512 baseline before 2K/4K/8K/16K. This candidate has been syntax checked, not exercised on a real model.

All model/optimizer/precision/rank/batch/accumulation settings and original source/split identities are retained. Isolated stage datasets are byte-identical copies of EXP-006's real examples. At 16K the selected real longest train document is 13,494 tokens; no synthetic capacity result is claimed.

## CPU verification

- `raw/unit_tests.log`: 24 tokenization-contract tests passed, two dependency deprecation warnings.
- `metrics/cpu_integration.json`: ten actual train/validation fixtures spanning all five configured capacities passed the installed preprocessing and response-only collation path, exact IDs/labels/masks, terminal EOT and negative target-loss/truncation guards. CUDA was not initialized and Unsloth was not imported.
- `metrics/cpu_lifecycle.json`: exact installed mode helpers, constructor statements and train-entry wrapper reproduce and correct flag overwrites on a CPU fixture. A tiny CPU operation using the exact extracted HF `GradientCheckpointingLayer` class executes once without grad and once with grad, with finite nonzero gradients. This validates the observer and HF wrapper, not Unsloth GPU offloading or model gradients.
- `raw/utf8_subprocess.json`: redirected emoji output succeeds with inherited UTF-8 settings.
- `raw/identity_verification.json`: pinned base revision/tokenizer files verified by streaming hashes, without loading weights.
- `raw/integrity_after.json`: protected historical experiment file hashes unchanged.

## Context results and comparison

512, 2048, 4096, 8192, and 16384 are all INCONCLUSIVE / NOT ATTEMPTED in this run because the startup gate failed. Actual lengths, memory peaks, optimizer times, target tokens/sec, gradients and parameter changes have no new GPU measurements. Memory savings versus disabled checkpointing cannot be estimated from these CPU tests.

The largest previously completed real sequence remains 508 tokens at configured capacity 512 in EXP-006. Its disabled-checkpoint baseline measured 7.835 GiB allocated, 8.355 GiB reserved, 9.951 GiB sampled total GPU use; warm optimizer-step mean 4.719 seconds and 1481.62 supervised tokens/sec. These are prior-run measurements, not new candidate results or a controlled on/off comparison. The 2043-token stage stopped for GPU headroom, not observed CUDA OOM. Neither 8K nor 16K has passed.

The earlier registered corpus length audit estimates 21,400/24,235 eligible written documents fit a 512-token configured capacity, leaving 2,835 longer documents. These are length-only corpus estimates with authorship caveats, not training-partition counts or independent GPU verification of each document; 508 is the actual verified sample length, not a newly established arbitrary-sequence limit. See EXP-20261108-011 metrics/lengths.json and EXP-006 notes. No new maximum or improved coverage is established here.

## Next step and remaining limitations

After at least 16 GiB RAM is available, use a fresh registered experiment copied from this candidate, recheck conflicts, disk, pinned hashes and resource gates, and rerun CPU checks. Start with unprofiled 512 only; verify actual checkpoint function identities, exact canonical CUDA batches, sampled layer forward/recompute pairs, finite nonzero gradients, adapter updates, validation and reload. Stop on any guard failure. Escalate only after that stage passes. Keep any kernel profiler capture separate from the memory-limit run and retain cuDNN-only dispatch throughout recomputation and validation. CPU buffer allocation alone is not evidence of active offloading; transfer behavior remains unresolved.

No full-corpus fine-tuning recommendation is justified yet. The likely remaining bottleneck is retained activations from disabled checkpointing, but actual memory savings and any offload/paging throughput penalty require a new measured run. This run is closed at its failed startup gate; do not append GPU results to it. Historical artifacts and production code remain unchanged. No dependency installations, deployments or commits occurred.

## Registration checks

`python -B -m project_pm check-manifest experiments/EXP-20261110-007-checkpoint-lifecycle/manifest.yaml` passed with zero errors/warnings. `python -B -m project_pm check` passed with zero errors and the two known historical unregistered-run warnings. The first manifest-check invocation incorrectly passed the directory instead of the manifest file; its argument error is preserved separately, and the corrected invocation passed. All 451 protected historical files are unchanged.
