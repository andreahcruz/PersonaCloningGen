# Checkpoint manifest

SHA-256 is of `adapter_model.safetensors`, rechecked after generation.

| Checkpoint | Path | SHA-256 | Role |
| --- | --- | --- | --- |
| Checkpoint 250 | `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250` | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` | Read-only start. Unchanged. |
| Arm A step 60 | `experiments/EXP-20261119-002-retrieval-conditioned-sft/snapshots/arm_a/step-60` | `0de09b39f07072f38abcb93336282d6ac5e3b1360f642213282951f70c6a747b` | Instruction-only continuation. Evaluated. Not promoted. |
| Arm B step 60 | `experiments/EXP-20261119-002-retrieval-conditioned-sft/snapshots/arm_b/step-60` | `7296bd6da51e7dbe288ec15559a80b89da43cc854c2b2f44d007e01553a063bb` | Notes continuation. Evaluated. Not promoted. |

Earlier saves remain under `adapter/arm_a` (35, 40, 60) and `adapter/arm_b` (40, 44, 60) because training resumed. They are recovery files. The false step-60 snapshot from the first 10-step stop was removed before these hashes were written. No adapter is merged or deployed.
