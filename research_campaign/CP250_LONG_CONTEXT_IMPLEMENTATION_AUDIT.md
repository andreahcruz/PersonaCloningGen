# Checkpoint 250 long-context implementation

Checkpoint 250 is the segment-006 QLoRA adapter. Its configured sequence ceiling was 16,384. The longest sequence it actually trained was 13,494 tokens. Across 2,400 logged batches, 19 were longer than 4,096 and 2 were longer than 8,192.

## Stack recorded for that run

The segment-006 environment and the current `host_finetune` environment are the same generation of packages used for this audit:

- Python 3.11.9
- PyTorch 2.10.0+cu128
- Transformers 5.5.0
- TRL 0.24.0
- PEFT 0.19.1
- bitsandbytes 0.49.2
- Unsloth 2026.5.2
- Unsloth Zoo 2026.5.1
- `liger_kernel` imports. `USE_LIGER_KERNEL` was 0 for checkpoint 250, so Liger was not on that training path.

Quantization was NF4 with double quantization and bfloat16 compute. The SFT microbatch was 1, gradient accumulation was 16, and the optimizer was 8-bit AdamW at 1e-4. The worker asserts Unsloth's gradient-checkpoint function and cuDNN-only scaled-dot-product attention: the math, flash, and memory-efficient backends are off.

## What kept long sequences on the card

The loss path does not build the full sequence-by-vocabulary tensor. Unsloth's fused cross-entropy chunks the hidden states, applies the LM head inside each chunk, and returns the summed token loss through a custom backward that keeps the hidden-state gradient rather than the logit graph. `host_finetune/finetune.py` sets `UNSLOTH_CE_LOSS_TARGET_GB` to 0.5 when the environment does not already set it. Segment-006's `environment.json` does not set it, so checkpoint 250 used that 0.5 GB default. Later SFT notes that name a 1.5 GB target are not the checkpoint 250 record.

One token of float32 Llama-3 logits is about 0.5 MB, not 0.5 GB. The installed chunk formula does not split a 4,096-token sequence at either 0.5 or 1.5 GB. It does split the 13,494-token case. The long-sequence runs also used Unsloth checkpointing. That implementation can offload activations to CPU. The feasibility log reported offload messages, and this audit did not measure those transfer volumes. The measured device figures below already show that the historical steps were not a small allocation sitting in a mostly empty card.

## Memory and time that were actually recorded

The feasibility run at the same 13,494-token document reported about 8.3 GiB peak PyTorch allocation, 8.7 GiB reserved, a sampled device peak of 10.2 GiB, and 171 seconds for a warm optimizer step. Segment-006's own log is higher at the device: `peak_gpu_used_mib` is 15,623 on a 16,303 MiB card, while per-step PyTorch allocation stayed near 6.5–7.3 GiB. The allocator figure and the device figure are different counters. The device counter used almost the whole card and did not, by itself, show a shared-memory overflow past 16,303 MiB.

The optimizations that made those steps possible were the chunked LM-head loss, cuDNN attention, 4-bit weights, bfloat16 compute, microbatch 1, and Unsloth checkpointing. 8-bit AdamW reduces optimizer state. The LoRA state is a few hundred megabytes, so it is not what made a 13,494-token forward fit.
