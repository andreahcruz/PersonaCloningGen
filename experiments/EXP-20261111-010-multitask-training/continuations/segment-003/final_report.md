# Segment-003 stopped at the runtime RAM floor

The detached continuation started from checkpoint 50 and stopped before global step 250. The supervisor terminated the worker after 1,453.7 seconds because available host RAM fell to 3.031 GiB, below the unchanged 4 GiB runtime floor. Return code 15. No automatic relaunch was performed.

## Restoration and progress

Exact restoration passed before optimizer step 51: all checked adapter, optimizer, scheduler, RNG, trainer-progress, sampler-cursor, and custom-history gates are true in `raw/pre_step51_verification.json`. The scheduler horizon remained 250 steps with the original 8-step warm-up. The first resumed window started at plan index 800.

The worker then completed optimizer steps 51 through 126 (76 steps). The sampler cursor reached 2,016. Gradients at step 126 were finite, with post-clip norm 0.299. The last completed step took 10.84 seconds and 8,576 supervised tokens (791 tokens/second).

Validation loss was 2.880375862121582 at the inherited step 50 and 2.777651786804199 at step 100. The step-100 checkpoint reloaded to the same loss. That is one post-warmup improvement, so the two-increase early stop did not fire. There is no validation point after step 100.

## Checkpoints

The recoverable boundary is `adapter/checkpoint-100`. Its adapter SHA-256 is `51ab5dd393d113001fdc8541eecf33adf18d0bdd804fd815bf4c1d1528008979`. The protected `best_checkpoint` copy has the same hash. Continuation state at that boundary: cursor 1,600, cumulative supervised tokens 1,222,904, scheduler horizon 250, best loss 2.777651786804199.

Checkpoint 50 was not modified. Its adapter SHA-256 is still `43e659a8ea6dadc25c27613adb2f97fd9becddc69f576136b3669b085827ba22`.

Steps 101–126 are not in a checkpoint. `TrainingArguments.save_steps` was 25, but the default callback saves on `TrainerState.save_steps`, and checkpoint 50 restored that value as 50. The next save under that restored interval would have been step 150. Steps 75 and 125 were therefore not written.

## Resources

| Measurement | Value |
| --- | --- |
| Available RAM before load | 12.308 GiB |
| Available RAM before step 51 | 10.359 GiB |
| Minimum available RAM | 3.031 GiB |
| Peak host consumption | 28.127 GiB |
| Peak commit | 56.830 / 75.154 GiB (75.6%) |
| Minimum GPU headroom | 1,538 MiB |
| Peak GPU used | 14,765 / 16,303 MiB |
| Peak paging | 82,532 pages/sec |
| Minimum free disk | 9.650 GiB |

The stopping sample failed the RAM floor. GPU headroom on that sample was still 3,072 MiB. The closest GPU headroom during the run was 1,538 MiB, two MiB above the 1,536 MiB floor. Commit stayed under 90%, and the sustained paging rule did not fire. No unrelated application was terminated.

## Replay, deviations, and validation limit

Steps 51–99 recompute the optimizer updates that the original run lost after checkpoint 50. Their discarded optimizer state was not restored. The new trajectory is the one saved at step 100.

Deviations from the original protocol: the 30-minute total cap was replaced by a 30-minute stalled-heartbeat watchdog and an 8-hour overall watchdog; startup RAM used the measured restoration drop plus the 4 GiB floor; checkpoints were requested every 25 steps but the restored trainer state kept a 50-step save interval. Dataset order, task mixture, token-weighted loss, hyperparameters, response masking, cuDNN attention, and gradient checkpointing were not changed.

Validation is still the frozen 16 short/medium rows. This run did not create a long held-out validation result.

Global step 250 was not reached. Another continuation would need a separate authorization and a fresh preflight; this process must not be relaunched automatically.
