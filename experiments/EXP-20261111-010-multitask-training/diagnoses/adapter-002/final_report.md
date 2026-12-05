# Checkpoint-50 restoration under the 8 GiB verification gate

Scope: load checkpoint 50, compare all 448 adapter tensors exactly, and restore optimizer, scheduler, RNG, sampler cursor, and trainer progress. No training step, generation, or judging.

Policy for this verification only: startup available RAM 8 GiB. Runtime floor remains 4 GiB available RAM, 1536 MiB GPU headroom, 90% commit, and 4 GiB free disk. Paging and timeout rules are unchanged. The 16 GiB startup gate for a later training launch is unchanged.

## Result

Restoration passed. Worker status is PASS. Optimizer updates during this verification: 0. Model forwards: 0.

The first launch reached the loaded base model and then stopped before `load_adapter` because the fresh Unsloth LoRA parameters were FP32 while the checkpoint is BF16. `load_state_dict` copies into the destination dtype, and `autocast_adapter_dtype=False` does not cast FP32 storage back to BF16. The retry kept the same public call and first changed the existing parameter storage to BF16 without replacing the Parameter objects. All 448 parameters were aligned from `torch.float32` to `torch.bfloat16`. That attempt is preserved under `raw/attempt1/`.

Corrected load: `load_adapter(..., adapter_name='default', is_trainable=True, autocast_adapter_dtype=False)`.

After the exact checks, the original Transformers loader was reproduced in memory. It promoted all 448 tensors to FP32 with zero differing elements. Optimizer state and RNG were unchanged by that comparison. Nothing was saved.

## 448-tensor equality

| Check | Result |
| --- | --- |
| Tensors | 448 / 448 |
| Category | exact |
| Names | 448 unique checkpoint names and 448 unique parameter names |
| Shapes | 0 mismatches |
| Dtypes | checkpoint and loaded values both `torch.bfloat16` |
| Values | `torch.equal` on CPU, 0 differing elements, max absolute difference 0 |
| Parameter identity | preserved for 448 / 448 |
| Optimizer data-pointer mapping | matches for 448 / 448 |
| Trainable | 448 / 448 |

Adapter SHA-256 remains `43e659a8ea6dadc25c27613adb2f97fd9becddc69f576136b3669b085827ba22`. All 12 checkpoint-50 files match the frozen hashes recorded before the load.

Optimizer: 448 state entries, every `step` is 50, state tensors match parameter numel, and the loaded state dict equals `optimizer.pt`. Scheduler last learning rate matches the checkpoint. RNG matches `rng_state.pth` before and after the equality checks. Trainer progress is global step 50 and epoch 0.2. Sampler cursor is 800 and `ignore_data_skip` is false. No resumed batch was drawn.

## Memory and headroom

Successful load, 66 samples, 35.5 seconds. Host RAM total 31.156 GiB.

| Measurement | Value | Limit | Headroom |
| --- | --- | --- | --- |
| Available RAM before load | 13.581 GiB | startup 8 GiB | 5.581 GiB |
| Minimum available RAM during load | 6.975 GiB | runtime 4 GiB | 2.975 GiB |
| Peak host consumption | 24.182 GiB | — | 6.975 GiB still available |
| Peak commit | 43.120 GiB of 75.154 GiB (57.4%) | 90% | 32.6 percentage points |
| Minimum GPU headroom | 7275 MiB of 16303 MiB | 1536 MiB | 5739 MiB |
| Peak paging | 715 pages/sec | sustained >1000 for 30s after 120s | not reached |
| Minimum free disk | 10.619 GiB | 4 GiB | 6.619 GiB |

No runtime threshold was approached closely enough to stop the worker. No user application was terminated. The failed first attempt also stayed above the runtime floor: minimum available RAM 6.663 GiB, minimum GPU headroom 7216 MiB, commit under 90%. Its paging spike of about 450,746 pages/sec lasted well under the 120-second arming delay.

## Startup gate and training approval

The 8 GiB startup gate was sufficient for this no-step restoration. Available RAM at launch was 13.581 GiB, and the lowest reading during the load was 6.975 GiB.

Checkpoint-50 to step-100 training is not ready for approval. This verification executed no training step. Available RAM at launch was below the unchanged 16 GiB training startup gate. The recorded peaks describe weight restoration only; a training step also allocates gradients and activations. Extending the 8 GiB gate to that run requires a separate decision after those peaks are accepted. The adapter-equality blocker for a later, separately approved continuation is cleared.
