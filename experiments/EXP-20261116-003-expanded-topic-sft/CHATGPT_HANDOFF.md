# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Do not start another training run from this result.

`experiments/EXP-20261116-003-expanded-topic-sft` finished one topic-conditioned QLoRA on the pinned Llama 3.1 8B Instruct 4-bit model. The schedule, data order, LoRA, and loss were unchanged. Training resumed from checkpoint 25, stopped for host RAM at step 131 after the longest document, and finished from checkpoint 131. The final adapter is `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`.

CUDA cache cleanup ran at 18 optimizer boundaries and returned about 7 GiB of unused reservation in a few tens of milliseconds. Dedicated free memory hit zero before cleanup at steps 51 and 143, then recovered. The 13,494-token window completed.

October 2026, retrieval off, puts this adapter +0.034 farther from the author than checkpoint 250, interval [+0.008, +0.060]. LinkedIn accounts for the movement. Blog, X, perspective, task adherence, and calibrated writing quality do not show a reliable difference. Completion is higher by 0.142, interval [+0.050, +0.242]. Copy failures are zero. The fixed-length style difference includes zero. Checkpoint 250 remains selected.
