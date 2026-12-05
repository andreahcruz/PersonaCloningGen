# FT-LCTX-01 — Long-context feasibility resource abort

Status: MEASURED resource-safety stop. Training feasibility remains INCONCLUSIVE.

EXP-20261109-001-long-context-feasibility was authorized for sequential 512/2048/4096/8192/16384 context tests. The first 512 stage was stopped during model loading, before forward/backward, optimizer update, validation, or checkpoint creation, because available system RAM dropped below the user-required 4 GiB floor. No longer stage was attempted. Only this run's child worker was terminated by its resource monitor; no other process was stopped.

## Outcomes

- 512: FAIL the resource-safety gate; INCONCLUSIVE as a model-training capacity test.
- 2048, 4096, 8192, 16384: INCONCLUSIVE, not attempted after baseline stop.
- Maximum reliably trainable context: not established by this experiment.
- Training throughput, optimizer-step timing, PyTorch allocated/reserved peaks, gradients, parameter updates, supervision/EOS runtime checks, validation and checkpoint reload: unavailable, because loading did not finish. Do not infer zero throughput or failed numerical correctness.

## Observed resources

Preflight: 9.10 GiB RAM available, GPU 2072/16303 MiB used, C: about 14.29 GiB free. At stage start available RAM was 7.40 GiB. The monitor sampled 27 times over 14.33 seconds; minimum RAM was 2.911 GiB. Peak observed device usage was 9627 MiB (9.40 GiB); minimum sampled dedicated GPU headroom was 6676 MiB (6.52 GiB), comfortably above 1.5 GiB. Peak commit usage was 60.725 GiB against a roughly 75.2 GiB commit limit. Peak reported page-file usage was 2.838 GiB. Windows psutil reports page-in/page-out as zero; these counters do not demonstrate absence of paging. Samples are device-wide and periodic, not process-specific or continuous peak measurements.

The log ended while loading model weights, at approximately 95/291 tensors. The proximate blocker is host RAM during startup, not measured GPU capacity or long-context attention. Large host allocation/commit growth during package/model initialization is observed; attribution among import/compilation/loading allocations is not established. The existing Windows unsupported expandable_segments warning and Xformers fallback remain; no attention/precision/optimizer/rank changes were made.

## Identity and sources

All base snapshot files and tokenizer files matched EXP-006 pins before execution. Base revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec; tokenizer.json SHA-256 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b. Fixed config inherited from EXP-007: NF4 double quantization, BF16, rank16/alpha32 on seven projection types, adamw_8bit, batch1/accumulation16, Unsloth checkpointing and assistant-only loss. Three optimizer updates were planned per stage; zero completed.

CPU-selected full train documents: 508, 2043, 4071, 7305 and 13494 chat tokens. The actual longest written document is cleaned blog line 2628 and has an existing train-family assignment. Its full text is preserved in config/longest_written.json. The largest eligible validation document under the recorded mapping is 1552 tokens. This is not a validation stress test at 16K. No synthetic capacity case was generated or executed. Blog bylines remain unverified; inherited training eligibility is not authorship certification.

## Coverage and next experiment

No measured context exists here from which to claim trainable corpus coverage or full-document feasibility. The prior CPU audit remains the source of length-only coverage: among 24235 length-eligible written documents, 23877 fit 2048, 24198 fit 4096, 24233 fit 8192, and all fit 16384 under that audit's prompts. These are not verified authored-only admission counts or new GPU results.

Proposed next experiment: repeat only the instrumented 512 baseline in a NEW registered run after sufficient host RAM is available, targeting at least 16 GiB available before startup as a conservative operational target, while retaining the same 4 GiB runtime floor. User-directed release of other application memory or a higher-RAM environment may be needed. Do not change model settings to force a pass. If baseline passes, authorize/continue the same bounded ladder with explicit actual lengths and full correctness checks. A successful 13494-token real-document test would answer the written-document objective; a synthetic 16384-token stress case must be separately labeled and would not establish authored-document quality.

## Verification

config/run.py is the complete execution harness; manifest.yaml records identities and commands. raw/512.log and raw/512_resources.json show the aborted load; metrics/summary.json records every planned stage. raw/cpu_checks.json verifies resource thresholds, dataset hashes, explicit repetition and disjoint train/validation families. raw/integrity_after.json confirms all 41 protected EXP-007/EXP-010 files unchanged. No full-corpus fine-tuning, downloads, package upgrades, commits or frozen-result edits occurred.
