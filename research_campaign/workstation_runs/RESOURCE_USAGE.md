# Resource usage

The longest smoke sequence was 13,443 tokens. That step allocated about 9.03 GB and left host RAM above 8 GB.

The first full process ran 1,329 seconds and stopped at step 57. Peak allocated GPU memory was 9.46 GB. Available host RAM was about 10.6 GB at step 1 and 384 MiB when the guard stopped training.

The resume ran 1,057 seconds, steps 58 through 103. Peak allocated GPU memory was 9.72 GB. The lowest available host RAM in that process was 3.74 GB. `torch.cuda.mem_get_info` reported no free GPU memory at the last steps while the model was still loaded. That reading is not a shared-memory diagnosis. The external samples are `experiments/EXP-20261122-008-styleadapted-identifier/metrics/memory.jsonl`.

Development generation used the 8,192-token window and 2,008 new tokens. The new drafts finished in about 16 minutes. No second GPU job ran during training or generation.
