# Training configuration

Fresh LoRA. Checkpoint 250 is checked by hash and is not loaded.

- Base: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`
- QLoRA NF4, BF16 compute, rank 16, alpha 32, dropout 0
- Targets: q, k, v, o, gate, up, down
- Max sequence 16,384
- Microbatch 1, gradient accumulation 16, final partial window kept
- AdamW 8-bit, peak learning rate 1e-4, cosine, 10 warmup steps, 319 optimizer steps
- Assistant-only token-mean cross-entropy, authentic end-of-turn token, no packing
- Attention: the same native cuDNN path used for checkpoint 250
- Checkpoints every 25 steps, two newest kept, optimizer and RNG saved
- No validation loss. The historical validation blogs are inside the training file, so a loss on them would not be a holdout.

Articles over the sequence limit: none of the 2,721 eligible blogs failed the 16,384 contract. The longest frozen sequence is blog:2628 at 13,494 tokens. No target was clipped.
