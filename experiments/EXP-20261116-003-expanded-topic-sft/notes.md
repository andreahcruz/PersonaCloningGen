# EXP-20261116-003 expanded topic SFT

The run finished 155 optimizer steps. The final adapter is `adapter/final`, sha256 `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`. Checkpoint 250 was not modified and stays selected. Its hash remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

Resume from checkpoint 25 replayed steps 26–37. Step 26 loss matched the interrupted log exactly. Later replayed losses differed by less than 0.001. The host-RAM floor stopped the process at step 131, after the 13,494-token window had completed, and checkpoint 131 was saved. The continuation from that checkpoint finished step 155. Epoch eval loss was 2.319. The mean of the 155 logged step losses is 2.214. The trainer's saved segment losses are not that mean.

CUDA cache cleanup ran 18 times, only at optimizer boundaries. The mean release returned about 7.0 GiB of reserved memory and about 7.6 GiB of dedicated free memory in 0.036 seconds, without changing the live allocation. Dedicated free read zero before cleanup at steps 51 and 143. Both recovered on that boundary. Instrumented steps averaged 20.6 seconds. Cleanup did not run on every step.

October 2026, retrieval off, compared 120 new cells with the reused checkpoint 250 rows. Style distance was +0.034, interval [+0.008, +0.060], so the new adapter is farther from the author on the pooled blog, LinkedIn, and X rows. LinkedIn was +0.100, interval [+0.053, +0.152]. Blog and X intervals include zero. The first-100-word style difference was +0.005, interval [−0.032, +0.042]. Perspective was +0.049, interval [−0.049, +0.149]. Task adherence was −0.004, interval [−0.017, +0.008]. Calibrated writing quality was +0.063, interval [−0.026, +0.156]. Completion was +0.142, interval [+0.050, +0.242]. Format and copy differences were zero, and both arms had zero copy failures. This does not replace checkpoint 250.

# Memory diagnosis


Question: why dedicated VRAM and host RAM were exhausted at the unchanged 16,384-token QLoRA configuration, and whether that configuration can stay inside dedicated VRAM.

Held fixed: pinned 4-bit Llama 3.1 8B Instruct, LoRA r=16, alpha=32, dropout=0, the seven target modules, sequence cap 16,384, AdamW 8-bit, learning rate 1e-4, cosine schedule, warmup 0.03, batch 1 with gradient accumulation 16, assistant-token mean loss, and checkpoint 250.

Training reached optimizer step 37. `metrics/training.json` has no exception, and no Python process remained. Checkpoint 25 is the last saved optimizer state. Its adapter hash is `21d1e172c7dc473d08ef8857cf9d6f2ce2c95a2ab4e6a4c741517adfd99b705c`.

`config/memory_probe.py` repeated one optimizer step at the observed window lengths and at the longest training document, 13,494 tokens. It did not read the training rows or write a checkpoint. The longest step completed with 6.26 GiB live PyTorch allocations, 12.10 GiB reserved, and 1.69 GiB dedicated memory still free. One `empty_cache` then dropped reserved memory to 7.46 GiB and raised dedicated free memory to 7.14 GiB. Live allocations stayed 6.15 GiB. Host RAM available fell to 7.82 GiB during the 13,494-token step and did not return when the CUDA cache was released.

This run is incomplete. Resume from checkpoint 25. Do not treat the probe losses as training losses.
