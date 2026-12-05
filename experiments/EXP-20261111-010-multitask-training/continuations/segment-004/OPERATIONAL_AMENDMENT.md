# Operational amendment for segment-004

This file records the resource policy approved for the checkpoint-100 continuation. It does not replace `experiments/EXP-20261111-010-multitask-training/config/run_protocol.json`.

The scientific run is unchanged: the same model, QLoRA, optimizer, 250-step scheduler, canonical-chat tokenization, frozen 4,000-example order, task mixture, token-weighted loss, accumulation, cuDNN attention, gradient checkpointing, and frozen validation set.

Resource stops no longer use the 16 GiB startup gate, the 4 GiB available-RAM floor, the 1,536 MiB free-GPU floor, the 512 MiB predictive margin, a 90% commit stop, an isolated paging spike, or a fixed 4 GiB disk reserve. Warnings begin below 1 GiB available RAM or above 90% commit. A stop requires sustained critical pressure: available RAM below 0.1 GiB for 30 seconds, hard faults above 5,000 pages/sec together with available RAM below 1 GiB for 60 seconds, commit above 98% for 30 seconds, or a monitor loop delayed more than 15 seconds during that hard-fault condition for 30 seconds. CUDA allocation failures, nonfinite loss or gradients, corrupted state, and failed checkpoint verification still stop the run. A stopped worker is not retried.

Checkpoint 100 restored `save_steps` 50. This continuation sets the live trainer state to 25 before the next optimizer step, so recovery checkpoints are due at 125, 150, 175, 200, 225, and 250. Validation remains due at 150, 200, and 250. Validation-loss increases do not stop the run.
