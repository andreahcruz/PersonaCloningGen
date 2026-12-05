# FT-MTASK-05 / EXP-20261111-010 — segment-002

The user-authorized retry passed the live resource preflight but failed the exact adapter equality gate before the first training forward pass and optimizer update51. The single worker exited with code1 after 38.031 seconds. No automatic modification or second launch occurred.

## Full-state verification

PASS: exact optimizer state restoration; exact scheduler state restoration and original250-step horizon/eight-step warm-up; Python/NumPy/Torch CPU/CUDA RNG restoration; Trainer step50/epoch0.2; sequential sampler starts at plan index800; custom validation history, best loss and early-stop counter restored. BF16 has no gradient scaler. The prefetched16 rows matched frozen visits800–815 and the denominator was11759 supervised tokens, but those rows were not trained.

FAIL: exact adapter comparison at config/worker.py:136. The assertion checks keys, shapes, dtypes and values; no per-tensor mismatch dump was recorded, so the precise difference is not established. First-forward RNG recheck, actual training masking/loss/recomputation checks and update51 were not reached. Full-state resume is NOT validated. Prior six CPU tests remain passing evidence for their tested scope only.

Read-only source inspection suggests a possible dtype cause: installed transformers/trainer.py:3393 calls model.load_adapter(..., is_trainable=True) without autocast_adapter_dtype=False; installed peft/peft_model.py:1330 defaults that option to True and :1488 casts adapter dtypes. The saved adapter is BF16. This is a hypothesis from the installed code, not a measured diagnosis of the vanished live tensors. Do not relax tensor equality or claim deterministic equivalence to discarded steps.

## Results and preservation

New optimizer steps:0. Global recovery point:50. New supervised-token exposure:0. No checkpoint100, new checkpoint hash, validation loss100, gradients or training throughput. The original journal still records99 historical completed updates, of which49 were unsaved. Best remains original best_checkpoint / checkpoint50 at validation loss2.880375862121582; adapter SHA25643e659a8ea6dadc25c27613adb2f97fd9becddc69f576136b3669b085827ba22. Recoverable exposure remains800 examples and611860 supervised tokens. All 85 protected original/prior-attempt files match their prelaunch hashes.

Dataset SHA25630722f21d3b59c17a30f63ebbba9418d2523dfb666f23d183fbd2b2da90d2ac4; sampling SHA2560d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17. No changes to samples, splits, model configuration, optimizer, loss normalization, scheduler horizon or evaluation protocol. Manifest and frozen.json record full provenance. Only output namespace changed from segment-001.

## Resources

Minimum startup RAM:16.648GiB (required16). Minimum monitored runtime RAM:10.561GiB. Peak device-wide GPU:9074MiB. Peak commit:55.215%. Minimum disk free:10.494GiB. New checkpoint bytes:0. No runtime resource violation; this was a correctness stop, not a timeout. Detailed telemetry and allocated/reserved pretrain readings are preserved in raw/.

## Smallest proposed next action

Preserve this failed namespace. In a separately approved repair attempt, record per-tensor dtype/key/value differences around adapter loading and test a narrowly scoped load_adapter(..., autocast_adapter_dtype=False) path that preserves original BF16 adapter parameters. Verify exact equality before optimizer/RNG restoration and again before the first forward; retain all other gates. If the mismatch has another cause, stop and diagnose it rather than forcing conversion. Only after verified restoration and fresh live preflight may checkpoint50 continue to100. No repair or further GPU run is executed here.

The future boundary-checkpoint design remains disabled and documented separately. Frozen validation still has16 short/medium rows, maximum1552 tokens, no long held-out band. No generation or rescoring ran.
