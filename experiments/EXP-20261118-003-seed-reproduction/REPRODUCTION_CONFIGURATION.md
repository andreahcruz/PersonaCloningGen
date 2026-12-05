# Reproduction configuration

Fresh LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Rank 16, alpha 32, dropout 0, seven projections, NF4 4-bit, BF16, maximum length 16,384, microbatch 1, accumulation 16, AdamW 8-bit, weight decay 0.01, peak learning rate 1e-4, cosine, warmup 8, 250 steps, max grad norm 0.3, assistant-only token-mean loss, no packing.

Checkpoint 250 is not the initialization. The 16-row validation loss used by the original trainer is not run. That loss did not select the weights, because `load_best_model_at_end` was false and the kept checkpoint is step 250.

This is a near-replication. The current Unsloth and Transformers builds are the ones already used for the November 18 runs, not a restored November 11 environment. CUDA nondeterminism was not fully pinned in the original (`full_determinism` was false), and the original RNG at step 100 was a restored state rather than a single uninterrupted process.
