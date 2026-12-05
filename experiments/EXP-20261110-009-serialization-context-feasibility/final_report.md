# EXP-20261110-009 — final reconciled feasibility report

## Outcome

**PASS under the bounded feasibility criteria through 13,494 actual tokens, configured maximum16,384.** The original supervisor continued independently of the chat and completed4K,8K and16K. No experiment worker remained at inspection. No successful stage was rerun, no interrupted attempt needed replacement, and no model loading, inference, GPU training or profiling was launched during reconciliation.

All five unprofiled stages completed three optimizer updates,48 accumulated microsteps, finite nonzero gradients, direct adapter-parameter changes, canonical CUDA batch checks, observed backward recomputation, bounded validation, checkpoint saving and adapter reload. The separate512 profiler stage also passed. Full-corpus training, writing-quality evaluation and long-run reliability were not tested.

## Unprofiled results

Memory values are GiB. Total-device peaks are sampled; PyTorch peaks take the maximum across saved step counters and final counters, including validation/reload. Throughput aggregates the two warm optimizer steps using supervised tokens only; the first cold step is excluded.

| Configured / actual train tokens | Status | Allocated / reserved peak | Sampled device peak | Minimum available RAM | Warm step seconds | Supervised tokens/sec | Recompute | Save/reload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 / 508 | PASS | 6.16 / 6.61 | 8.59 | 12.83 | 6.76 | 1,034 | Yes | PASS |
| 2,048 / 2,043 | PASS | 6.98 / 8.52 | 9.95 | 12.57 | 20.98 | 1,507 | Yes | PASS |
| 4,096 / 4,071 | PASS | 6.92 / 8.63 | 10.06 | 13.07 | 41.83 | 1,529 | Yes | PASS |
| 8,192 / 7,305 | PASS | 7.25 / 8.49 | 9.92 | 13.77 | 79.76 | 1,451 | Yes | PASS |
| 16,384 / 13,494 | PASS | 8.29 / 8.74 | 10.16 | 12.53 | 170.65 | 1,259 | Yes | PASS |

The longest actual tested sequence is13,494, not16,384. The8K stage used7,305 actual tokens. No synthetic exact-capacity test was run. Each stage repeats one real training document sixteen times per accumulation cycle; these are short instrumented smoke tests, not full-corpus throughput estimates or independent-document replication. Raw cold-step and stage-wall times are retained in `metrics/reconciled_report.json`.

## Serialization repair and lightweight validation

EXP-008 failed in Transformers `Trainer._save` at `torch.save(self.args, training_args.bin)`. Adapter tensors had already been written. The unserializable object was the harness's worker-local `CheckpointConfig` subclass, not a defective adapter tensor or Trainer-state JSON object.

The isolated correction retains the original importable `UnslothSFTTrainer.UnslothSFTConfig` and applies checkpoint settings to the filtered constructor dictionary. No local configuration subclass is introduced. `config/serialization_test.py` executed the exact shared-harness argument construction without loading model weights. The actual library configuration passed `torch.save` and a restricted `weights_only=True` load using an explicit allowlist of known library configuration/enumeration types; all132 dictionary fields matched. None, invalid lengths and an invalid optimizer were rejected. The test imported the runtime stack, including tiny CUDA setup operations, but loaded no model and ran no training/inference.

The worker repeats the actual-argument round-trip before Trainer construction and verifies the Trainer-produced `checkpoint-3/training_args.bin` afterward. Each saved argument diagnostic reports132-field equality. No unrestricted arbitrary unpickling is used. The direct before/after LoRA parameter assertion passed, the final adapter hash matches its raw result, and loading the saved adapter into a new adapter name reproduced bounded validation loss exactly. Optimizer-resume-from-checkpoint behavior was not tested.

## Runtime correctness

The base/tokenizer pins remain revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`; each worker verifies file hashes before model loading. NF4/BF16 QLoRA, rank16/alpha32, seven projection groups, AdamW8bit, batch1/accumulation16, seed42 and the approved learning-rate schedule are preserved. Dataset and split contents are unchanged, with isolated output paths.

Actual CUDA IDs, labels and attention masks match canonical-chat.v1. Batch fingerprints record one BOS at0, full ordered target preservation, intended first-target supervision and terminal EOT supervision. No truncation or target-mask guard failed. The longest training record exactly matches `config/longest_written.json`: cleaned blog source_line2628, train family `c430339b5da0d1721db066070e136023bce246ed52429b0c256389d354fa51f8`, body SHA256 `2c842e1e428fca6f9deed9935723a558e51c47ad807af261cd0de0433b8e4037`.

The constructor's inference-mode transition is logged, followed by supported `for_training(True)` restoration. All33 recorded checkpoint flags remain enabled for actual training. At each stage, sampled layers0 and31 each show48 no-grad forwards alternating with48 grad-enabled backward recomputations. This proves actual sampled-region recomputation beyond flags; other layers were not individually observed.

The cuDNN-only public SDPA context disables math/Flash/efficient alternatives at every prepared batch and restores prior flags on exit. Runtime attention selection is `sdpa`. The separate512 profiler captured native cuDNN attention forward/backward and no math SDPA operator. Higher contexts retain forced-backend guards; they were not separately profiled. Generic Flash/Xformers startup messages do not identify the executed kernel. Profiler memory/performance is excluded from the table.

CPU buffers, smart-offload and double-buffering messages were observed. Transfer volumes and effective activation-offload savings remain unquantified; these messages/allocations alone are not proof of measured offloading.

## Validation and safety

| Configured context | Validation tokens | Validation loss | Reloaded loss |
| --- | --- | --- | --- |
| 512 | 509 | 2.5414755344 | 2.5414755344 |
| 2,048 | 1,552 | 2.4608201981 | 2.4608201981 |
| 4,096 | 1,552 | 2.4529845715 | 2.4529845715 |
| 8,192 | 1,552 | 2.4608058929 | 2.4608058929 |
| 16,384 | 1,552 | 2.4589767456 | 2.4589767456 |

Long-document training is verified, but full-length long-document validation is not. These losses are feasibility checks, not evidence of writing-quality improvement.

The existing supervisor successfully completed monitoring and exited. Reconciliation checked every persisted sample: runtime RAM>=4GiB, dedicated GPU headroom>=1.5GiB, commit<90%, disk>=4GiB. Supervisor/worker enforce>=16GiB RAM before each model load. Every worker returned0 with no safety stop. At the largest stage, sampled headroom stayed>=5.76GiB, peak commit was approximately50.05% of the limit, and stage wall time538.98s was below30minutes.

Some Pages Input/sec readings were high, particularly at8K; no sustained low-utilization paging stop was triggered. Hard faults can include mapped-file reads and are not independently proof of page-file thrashing. Sampling is approximately0.5s plus query overhead, so sub-sample excursions cannot be excluded. All observed samples passed.

## Coverage and next step

The registered EXP-20261108-011 length audit contains24,235 eligible cleaned written-source documents:3,466 blogs,809 LinkedIn and19,960 X. Its maximum formatted length is13,494, and the actual longest eligible training example now passes at that length. Estimated length coverage is therefore **24,235/24,235 (100%); zero over-length documents** under that audit's instruction/template construction.

This is length coverage, not individual GPU training of every document or authorship certification. Eligibility and historical split ownership were preserved; the longest blog is video/transcript-related. A newly constructed training dataset must retain its explicit eligibility policy and recompute its own exact lengths.

Complete-document QLoRA is feasible for the tested real-document lengths on this hardware and stack under bounded criteria. Configured maximum16,384 accommodates the audited corpus, while the largest actually verified sequence remains13,494. The next separately approved experiment should be a longer mixed-document pilot with full-length validation, sustained resource monitoring and explicit resume verification before a full-corpus run. No full-corpus training, dependency changes, deployment or commit occurred here.

## Evidence and preservation

- Primary results: `metrics/{512,2048,4096,8192,16384}.json` and supervisor `metrics/summary.json`.
- Structured reconciliation: `metrics/reconciled_report.json`; verifier: `config/reconcile.py`.
- Lifecycle, device fingerprints and telemetry: `raw/*_lifecycle.json`, `raw/*_device_batch.json`, `raw/*_resources.json`.
- Actual argument round-trips: `raw/*_worker_training_args.json` and `stages/*/adapter/checkpoint-3/training_args.json`.
- Separate kernel trace: `raw/512_profile_profile_operators.json` and `metrics/512_profile.json`.
- Adapter outputs: `stages/`; profiler outputs are isolated under `profiling/`.

All620 protected historical files were rehashed unchanged. All346 pre-existing training artifacts were hash-checked unchanged during reconciliation. Original manifest and notes are preserved in `raw/reconciliation/manifest.before.yaml` and `notes.before.md`. Final process inspection shows no other Python jobs; external desktop/device usage is separate from the experiment's measured peaks. No GPU continuation or rerun was necessary.

## Project checks

Manifest validation passed with zero errors/warnings. Project-state validation passed with zero errors and the two known historical unregistered-run warnings. Exact logs and verification summary are under raw/reconciliation/.
