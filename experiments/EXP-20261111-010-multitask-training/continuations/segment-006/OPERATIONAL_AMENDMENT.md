# Operational amendment for segment-006

This file records the resource policy approved for the checkpoint-100 continuation and the checkpoint-verification corrections. It does not replace `experiments/EXP-20261111-010-multitask-training/config/run_protocol.json`.

The scientific run is unchanged: the same model, QLoRA rank 16, alpha 32, dropout 0, target modules q/k/v/o/gate/up/down, optimizer, 250-step scheduler, canonical-chat tokenization, frozen 4,000-example order, task mixture, token-weighted loss, accumulation, cuDNN attention, gradient checkpointing, and frozen validation set.

Resource stops are the segment-004 policy. Warnings begin below 1 GiB available RAM or above 90% commit. A stop requires sustained critical pressure. CUDA allocation failures, nonfinite loss or gradients, corrupted state, and a real adapter-configuration or checkpoint-verification failure still stop the run. A stopped worker is not retried.

Segment-004 serialized `training_args.bin` while `save_total_limit` was temporarily 0. Segment-006 leaves that value at 3 during serialization and rotates only after verification. A failed new checkpoint is moved to `quarantine/`.

Segment-005 compared the raw SHA-256 of `adapter_config.json` with checkpoint 100. PEFT stores `target_modules` and `exclude_modules` as sets and writes `list(set)` without sorting (`peft/config.py` save_pretrained). The step-125 file had the same seven module names in a different order and no other field changes. Segment-006 compares the parsed configuration after sorting those two set fields. Any change to rank, alpha, dropout, the module set, or any other field still fails verification.

Checkpoint 100 restored `save_steps` 50. This continuation sets the live trainer state to 25 before the next optimizer step. Recovery checkpoints are due at 125, 150, 175, 200, 225, and 250. Validation remains due at 150, 200, and 250.
