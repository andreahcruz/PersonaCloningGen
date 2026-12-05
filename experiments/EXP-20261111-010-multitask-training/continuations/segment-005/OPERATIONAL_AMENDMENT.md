# Operational amendment for segment-005

This file records the resource policy approved for the checkpoint-100 continuation and the checkpoint-save correction. It does not replace `experiments/EXP-20261111-010-multitask-training/config/run_protocol.json`.

The scientific run is unchanged: the same model, QLoRA, optimizer, 250-step scheduler, canonical-chat tokenization, frozen 4,000-example order, task mixture, token-weighted loss, accumulation, cuDNN attention, gradient checkpointing, and frozen validation set.

Resource stops are the segment-004 policy. Warnings begin below 1 GiB available RAM or above 90% commit. A stop requires sustained critical pressure: available RAM below 0.1 GiB for 30 seconds, hard faults above 5,000 pages/sec together with available RAM below 1 GiB for 60 seconds, commit above 98% for 30 seconds, or a monitor loop delayed more than 15 seconds during that hard-fault condition for 30 seconds. CUDA allocation failures, nonfinite loss or gradients, corrupted state, and failed checkpoint verification still stop the run. A stopped worker is not retried.

Segment-004 serialized `training_args.bin` while `save_total_limit` was temporarily 0, then compared it with the live value 3. Segment-005 leaves `save_total_limit` at 3 during serialization. Trainer checkpoint rotation is suppressed until verification passes, then only verified checkpoints in this segment are retained, with the newest three kept. A failed new checkpoint is moved to `quarantine/` and is not deleted. Checkpoint 100 is outside this adapter directory and is not eligible for retention.

Checkpoint 100 restored `save_steps` 50. This continuation sets the live trainer state to 25 before the next optimizer step, so recovery checkpoints are due at 125, 150, 175, 200, 225, and 250. Validation remains due at 150, 200, and 250. Validation-loss increases do not stop the run.
