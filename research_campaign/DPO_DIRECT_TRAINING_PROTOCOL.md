# Direct DPO protocol

Experiment `EXP-20261127-001-dpo-direct-and-completion`. One new training run. Checkpoint 250 is not the initial policy and is not modified.

## Initialization

- Pinned snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.
- Fresh LoRA, rank 16, alpha 32, dropout 0, bias none, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Seed 298, set with `torch.manual_seed` and `torch.cuda.manual_seed_all` immediately before `get_peft_model`. The seed is recorded in `config/DECLARED_BEFORE_JUDGMENT.json`, which was written before the process started.
- The run refuses to train unless every `lora_B` matrix is all zeros and the first chosen sequence has the same log probability with the adapter enabled and disabled, within 1e-4. That is the check that the fresh adapter does not change the initial model.
- Frozen reference: the same loaded model with the adapter disabled. Policy and reference log probabilities are compared at initialization and must agree within 1e-4.

## Recipe

- Pairs: `experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl`, original order, stored strings, no regenerated rejections.
- Ceiling 896, kept so the run matches the optimized short-context control. The card can hold longer sequences. This ceiling is a comparison choice.
- Beta 0.1. AdamW at a constant 5e-6. Library defaults. Gradient clip 1.0. No scheduler.
- 24 steps, one pair per step, `step % 12`, each pair twice.
- Sequence-summed DPO through the chunked cuDNN implementation used for the 896-token control. The loss argument is `beta` times the raw log-probability margin. Prompt tokens stay masked. A truncated completion does not receive an extra stop token.
- Checkpoints and optimizer states at steps 6, 12, 18, and 24.

Checkpoint 250's safetensors hash and the original DPO directory hash are checked before training and again at the end. Neither file is written.
