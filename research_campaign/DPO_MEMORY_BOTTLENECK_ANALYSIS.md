# Where the DPO path spends memory

The eager DPO log probability calls the full model, keeps the bf16 logits, casts them to float32, and runs log-softmax over all 128,256 vocabulary rows. Only the completion tokens, including a supervised end-of-turn token when the completion is not cut, enter the sum. Prompt positions are masked after the shift. Chosen and rejected are differentiated one after the other, which was already verified against a joint backward.

That is still enough to miss the checkpoint 250 path. The custom loop never calls Unsloth's fused cross-entropy. At 5,137 tokens the eager smoke test peaked at 20,566 MiB of PyTorch allocated memory and took about six minutes. The card reports 16,303 MiB, so that 20.6 GiB figure is allocator memory past dedicated VRAM. It is the shared-memory fallback, not a second physical card and not merely reserved-but-unused capacity.

## What was active, and what was not

4-bit NF4 weights, bfloat16 compute, and `use_cache=False` were active. Calling `gradient_checkpointing_enable` on the Peft model did not checkpoint the decoder while Peft left the base layers in eval mode. Forcing the decoder into train mode, with LoRA dropout still zero, made the first layer run again on the backward pass. Recomputation was real. It was not sufficient while the LM head still materialized the full logit tensor.

A direct call to the installed fused loss, with its 1.5 GB target, returned one chunk at 4,096 tokens. The decoder forward alone then peaked at 10.7 GiB, and the following backward peaked at 15.3 GiB. Switching that same unchunked pass to cuDNN-only attention lowered the backward peak to 13.8 GiB. The remaining gap versus checkpoint 250 was the unsplit logit tensor.

Reference log probabilities use the same checkpoint 250 adapter under `no_grad`. They are cached as Python floats. No second model is loaded, and the adapter is not disabled.

TRL 0.24 can call Liger's fused linear DPO loss, and `liger_kernel` does import. That loss divides by the paired batch and is built for a packed chosen/rejected tensor. It was not required once the summed completion log probability could be obtained from the chunked cross-entropy. No package was upgraded.
