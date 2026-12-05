# Checkpoint manifest

| Checkpoint | Path | SHA-256 of `adapter_model.safetensors` | Role |
| --- | --- | --- | --- |
| Checkpoint 250 | `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250` | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` | Read-only start. Unchanged after both arms. |
| Arm A step 115 | `snapshots/arm_a/step-115` | `2d3444ee98cf512142d3c5ade4cbd442af1d056d4e43ac0c2573899f00f00686` | Title-only final. Primary Arm A checkpoint. |
| Arm B step 115 | `snapshots/arm_b/step-115` | `97d8a2b3bd13247160b9c8db0680574e49c683909a809898f6711a03d390f0ba` | Reverse-instruction final. Primary Arm B checkpoint. |

Diagnostic snapshots, not candidates, are at steps 29, 58, and 86 for both arms. Arm B also kept the resume files `adapter/arm_b/checkpoint-59` and `checkpoint-87`. No adapter was merged or promoted.
