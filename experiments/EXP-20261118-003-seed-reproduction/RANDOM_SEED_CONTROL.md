# Seed control

Original trainer seed: 42. Original data seed: 3407. The data seed did not change visit order because the sampler was sequential.

Reproduction seed: 43, used for LoRA initialization and the trainer seed. Visit order is the same file order.

Dropout is 0, so the seed does not change a dropout mask. It does change the fresh LoRA draw and any CUDA randomness the current kernels still have. It does not isolate initialization from those kernel effects. The comparison uses the final step-250 adapter, not a searched intermediate checkpoint.
