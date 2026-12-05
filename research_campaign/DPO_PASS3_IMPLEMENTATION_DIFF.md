# Pass-3 implementation comparison

Passes 1 and 2 are `experiments/EXP-20261128-001-dpo-cp250-multitask/config/train_multitask.py`. Pass 3 is `experiments/EXP-20261129-001-dpo-multitask-extend/config/train_extend.py`. Both import `probe.py` from `EXP-20261126-006-dpo-memory-optimization`. Recorded package snapshots match: torch 2.10.0+cu128, transformers 5.5.0, trl 0.24.0, peft 0.19.1, bitsandbytes 0.49.2, unsloth 2026.5.2. No separate environment freeze was taken at the pass-3 launch.

## Same computation

Both runs use sequence-summed DPO, beta 0.1, and the same margin and backward weights: chosen weight `-sigmoid(-margin) * beta`, rejected weight `+sigmoid(-margin) * beta`. The pre-update loss is `-logsigmoid(margin)`. Gradient clipping is 1.0. The optimizer is a new `AdamW` object only so `load_state_dict` can fill it. Its restored hyperparameters are learning rate 5e-7, weight decay 0.01, betas 0.9 and 0.999, epsilon 1e-8. Effective batch size is one pair. The sequence ceiling is 5,137. Completion masking and the appended end-of-turn rule live in the shared `pack()`. Vocabulary loss uses `CHUNK_TOKENS` 1024 and fused cross-entropy. Attention is cuDNN SDPA, with flash, memory-efficient, and math SDPA disabled. Quantization is NF4, double quant, bfloat16 compute. The frozen reference is checkpoint 250. The reference cache is the original file, with init gap 0.0. `chunked_logprob` calls `enable_checkpoint`, which enables gradient checkpointing with `use_reentrant` false and aborts if the first layer is not checkpointing.

The historical 1e-3 absolute gradient test and the 0.01 relative-L2 gate remain failed. They were not reopened or marked passed.

## Adopted production changes

These do not change the update formula:

- The run is a new process and a new experiment directory. Passes 1 and 2 were one process.
- The reference cache is read and not rebuilt.
- Preference-panel scoring runs only at step 12,000. Recovery checkpoints at 9,000, 10,000, and 11,000 are not scored.
- The progress print during that panel is every 400 rows rather than every 200.
- The CPU memory-status call was removed from `resources()`. CUDA synchronization and `nvidia-smi` still run on every step. Synchronization was not reduced.
- Adapter movement is measured from the post-load weights and labeled `adapter_l1_from_resume`.
- The pass-3 order is the prewritten seed `2984002`.

## Rejected benchmark, not a production change

`bench_checkpoint.py` compared checkpointing on and off in memory on a disposable load of the pass-2 adapter. It did not save an adapter. Relative gradient L2 on the short tasks was about 0.014, above the historical 0.01 bar. Checkpointing stayed on. Pass 3 calls the same `chunked_logprob` path, which turns checkpointing on for every forward and backward.

No batch-size change, sequence packing, optimizer swap, loss change, chunk-size change, precision change, or reference-identity change was adopted.

No detected implementation difference changes the DPO update. The real process difference is that pass 3 starts by reloading the step-8,000 weights and Adam state instead of staying inside the original process.
