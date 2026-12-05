# Training configuration

Fresh LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Checkpoint 250 is not an initialization.

NF4, BF16 compute, rank 16, alpha 32, dropout 0, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. Sequence limit 16,384. Microbatch 1. Accumulation 16, and the final short window is kept. AdamW 8-bit. Learning rate `1e-4`. Cosine schedule. Warmup is `ceil(0.03 * steps)` from the frozen file. Assistant-only labels. No packing. Unsloth checkpointing, cuDNN scaled-dot-product attention, chunked cross-entropy target 1.5 GB, and expandable CUDA segments. Cache release runs only after an optimizer step, and only when dedicated free memory is under 2 GiB with at least 1 GiB reclaimable, or under 1 GiB outright.

Checkpoints land every 25 steps. A rerun resumes the newest complete checkpoint and keeps the same step horizon. Three low host-RAM readings under 1 GiB, or three dedicated-memory readings under 256 MiB after a release, stop the run and save.

Deviations from the 250-step run, fixed before launch: session roundups removed, added social windows, a longer step horizon, and the measured cache release from EXP-20261116-003. The optimizer, LoRA, loss, and prompt template are the same family as that run.
