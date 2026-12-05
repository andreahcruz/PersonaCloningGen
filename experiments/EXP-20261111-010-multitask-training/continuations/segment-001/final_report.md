# FT-MTASK-05 / EXP-20261111-010 — segment-001

Status: BLOCKED at live startup RAM gate. The supervisor did not launch a model worker. No optimizer update, model initialization, GPU resume check, validation or checkpoint save occurred.

## Verification and execution

Six CPU tests passed: frozen plan and offset 800, actual checkpoint-50 optimizer/scheduler/RNG structure, RNG preservation, synthetic full-state update-51 equivalence, proposed boundary eligibility, and no CUDA initialization. The synthetic test does not establish deterministic equivalence to the original discarded GPU steps. Full GPU adapter/optimizer/scheduler/RNG restoration, exact first-forward RNG, masking, token-weighted loss, cuDNN attention and effective recomputation gates are implemented but NOT RUN. Therefore full-state resume correctness is not yet validated.

The isolated worker retains original max_steps=250 and eight-step warm-up, resumes the full sequential dataset with Trainer skipping 800 rows once, restores custom cursor/exposure/history, and stops at global100. Startup and runtime thresholds remain unchanged. Original frozen runtime/data hashes match. All 64 protected original files match their before hashes, including checkpoint50, best copy, logs, original timeout and discarded-step evidence.

## Live resource gate

Available RAM samples: 9.197479 and 9.460999 GiB. Required:16 GiB. Minimum shortfall:6.802521 GiB (7,304,151,040 bytes). Latest sample shortfall:6.539001 GiB.

GPU headroom minimum:13925 MiB. Commit maximum:46.256%. Disk free minimum:10.494 GiB. Paging second sample:17.268 pages/sec; first sample is the expected counter initialization. No conflicting Python jobs. Only startup RAM failed. No applications terminated.

## Recovery and results

Actual segment steps:0; additional supervised tokens:0; no new checkpoint/hash or step100 validation result. Throughput and training resource peaks: not measured. Latest recoverable global step remains50, even though the original journal recorded99 completed steps. Source adapter SHA256:43e659a8ea6dadc25c27613adb2f97fd9becddc69f576136b3669b085827ba22. The original checkpoint50 and best_checkpoint remain protected; original validation loss2.880375862121582. Recoverable exposure remains800 examples /611860 supervised tokens. No new task exposure.

Dataset SHA256:30722f21d3b59c17a30f63ebbba9418d2523dfb666f23d183fbd2b2da90d2ac4. Frozen plan SHA256:0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17. Model and package provenance are in manifest.yaml; continuation code/data identities are in config/frozen.json. No optimizer, sampling, loss, scheduler or evaluation changes were executed.

## Next action

Not ready to train until fresh live startup RAM is at least16 GiB and all GPU resume gates pass before update51. Preserve this failed preflight and its one-attempt marker; a subsequent attempt requires a separate namespace. Do not continue past100 or launch another segment automatically.

The optional future boundary-checkpoint design is documented separately and remains disabled. It proposes a single full-state save at a safe optimizer boundary after25 minutes, leaving five minutes before the unchanged hard30-minute cap. Validation and best-loss selection remain on the original schedule. Original sampled checkpoint growth took roughly3.30 seconds; this is not an isolated storage benchmark. The design discusses retention, temporary storage and required overhead measurements.

The frozen validation set still contains16 short/medium examples, with maximum1552 tokens and no long-document held-out band. No generation evaluation or existing-output rescoring ran.
