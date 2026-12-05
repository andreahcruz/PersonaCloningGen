# EXP-20261111-010 interruption and recovery review

**STOPPED by the 30-minute runtime limit. No worker remains active. Latest completed optimizer step: 99. Latest recoverable checkpoint: 50. No continuation was launched.**

The read-only Windows process inventory returned no Python processes before this CPU inspection began. The supervisor recorded exit code 15 and stop reason`30_minute_runtime_limit` at 1800.25seconds (1801 seconds including shutdown). The last heartbeat agrees with that stop. This was not a reported nonfinite-loss, masking, attention, checkpoint-integrity, or memory-floor failure.

## Recoverable state

`adapter/checkpoint-50` and `best_checkpoint` are byte-identical for all 12 files. Adapter SHA256 is `43e659a8ea6dadc25c27613adb2f97fd9becddc69f576136b3669b085827ba22`.

- Adapter: 448 BF16 tensors, 41,943,040 parameters, all finite. During the original run, saved tensors matched the live adapter, were reapplied, and validation loss reproduced 2.880375862121582 exactly. Baseline validation was 3.5885543823242188. These are loss observations, not persona-quality measurements.
- Optimizer: 448 state entries in two parameter groups, every step counter 50; stored floating tensors finite. CPU deserialization passes. The original reload check read this file but did not load it into a fresh optimizer.
- Scheduler: saved `last_epoch=50`, `_step_count=51`, next stored learning rates 9.275026964740101e-05. CPU deserialization passes. Full scheduler restore was not exercised in the original adapter reload test.
- Scaler: no`scaler.pt`; saved configuration is BF16=true,FP16=false. An FP16 gradient scaler is not applicable.
- RNG: Python, NumPy, CPU and CUDA states are present. Python/NumPy/CPU states validate using isolated CPU generators; CUDA state format is present but was not restored on a GPU. The original adapter reload did not restore RNG.
- Sampler/progress: the saved Trainer state has`global_step=50`,epoch0.2,gradient accumulation 16,and`ignore_data_skip=false`. The sampler is sequential over the frozen4,000-row plan. The next plan index is 800 (zero-based),`blog:1309:opening`. There is no standalone sampler-state file; position is deterministically reconstructible from 50 × 16. Restore the custom cursor as well as Trainer's skip position; do not both slice the dataset and skip 800 rows.
- Custom state: the runner initializes`cursor=0`,empty validation history,zero increase counter and infinite best loss. These fields are not in saved Trainer callbacks. They must be reconstructed from the step 50checkpoint and saved validation record. Step50is the first post-warmup validation, so its consecutive-increase count is 0. The best loss is 2.880375862121582.

The checkpoint is at an optimizer boundary, so partial accumulated gradients are not needed to resume that boundary. It represents 800 examples and 611,860 supervised tokens. The process later completed 49 additional updates (784 examples) that are **not recoverable as model/optimizer state**. The journal accounts for 99 steps, 1,584 examples and 1,212,571 supervised tokens. A partial step 100may have occurred before termination; its exact work was not persisted and cannot be claimed.

The journal's initial`status: FAIL` field is only a default that would be replaced on clean completion. It is not evidence of a numerical failure. The authoritative stop is the supervisor timeout.

## Timeout versus first checkpoint

The first checkpoint bytes appeared at 994.890 seconds (16.58 minutes); checkpoint plus protected best copy were complete by 998.187 seconds (16.64 minutes). Thus **this timeout occurred after the first checkpoint**, but before a step 100checkpoint. There is no step 99 or 100 adapter snapshot.

The design can time out before its first scheduled checkpoint: a hard 30-minute wall-clock limit includes loading, preparation and 50 training steps, and it performs no emergency save. The current measurements do not guarantee another attempt reaches a save before the deadline. Changing this policy has not been authorized or implemented.

## Smallest proposed continuation — approval required

1. Create a separate continuation output namespace; preserve both current checkpoint copies and all original evidence. Do not alter the frozen dataset, plan, loss, model, validation subset or scheduler horizon.
2. Prepare and CPU-test a narrow resume wrapper that restores adapter, optimizer, scheduler, applicable RNG, Trainer progress, custom cursor 800, exposure counters and step 50best/validation history. Keep the original 250-step scheduler horizon and completed 8-step warmup; do not create a fresh 50-step schedule.
3. Verify restored state before any update. Avoid the original wrapper's unconditional initial evaluation before RNG restoration. Its post-save adapter validation also occurs after RNG capture, so bit-for-bit reproduction of the discarded trajectory is **not established**; any validation during resume must preserve/restore the checkpoint RNG before training.
4. After fresh unchanged resource preflight, propose **one segment from checkpoint 50 through checkpoint 100**, then save/reload-verify and stop for review. This replays the lost 49 updates and adds one durable update; it does not recover step 99 in place. Retain the 30-minute cap and all safety thresholds. No automatic further segment or restart.

A later continuation all the way to global step 250 would require 200 updates from checkpoint 50, in addition to the original 99 completed updates:299 physical optimizer updates in total, including 49 discarded/replayed updates. That extra work must be explicit in any future approval. Neither segment nor longer continuation has been executed.

The surviving step 50 adapter may be evaluated only under a separate approval. Long-validation coverage remains unchanged: the existing validation set has short/medium examples only. No generation or scoring was performed.

## Preservation and checks

The CPU inspection loaded checkpoint tensors/state only; it instantiated no model and initialized no CUDA context. All 54 existing checkpoint, configuration, raw-log and metric files hashed before/after inspection remain unchanged. Frozen input hashes pass. New evidence is confined to `recovery_review/`; project coordination records identify the stopped task. The original manifest, worker, sampler, checkpoint cadence and thresholds were not edited.

Machine-readable detail: `checkpoint_review.json`; observed exposure/resource summary: `observed_training_summary.json`. No dataset reconstruction, duplicate worker, restart or overwrite of completed artifacts occurred.
