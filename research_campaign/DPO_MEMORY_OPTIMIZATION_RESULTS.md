# DPO memory optimization

The replacement log probability runs the decoder only, masks prompt labels with `-100`, and shifts exactly as causal cross-entropy does. The completion sum, including the end-of-turn token when it survives truncation, is the negative of Unsloth's summed cross-entropy with `n_items` equal to one. Chunks are fixed at 1,024 tokens, about 0.5 GiB of float32 logits, because the installed target-size formula does not split the sequences we care about. Attention is forced to the cuDNN backend. The decoder stays in train mode so gradient checkpointing recomputes layers. Chosen and rejected still run in sequence. The reference values stay on checkpoint 250.

No adapter was saved. Every update was discarded with the process.

## What changed the peak

At 4,096 tokens the eager path peaked at 15,487 MiB allocated and 311 seconds. The fused call that still used one logit chunk peaked at 15,318 MiB and 34 seconds: faster, because it no longer added a full float32 log-softmax on top of the bf16 logits, and still on the edge of the card. cuDNN-only attention on that unsplit pass removed about 1.5 GiB.

Forcing 1,024-token chunks, with cuDNN attention and working checkpointing, is the change that moves the long article off that edge:

| Tokens | Kind | Peak allocated | Reserved | Device used | Seconds |
| --- | --- | --- | ---: | ---: | ---: |
| 896 | real pair | 7,722 MiB | 9,014 | 10,536 | 3.9 |
| 2,048 | real pair | 8,268 | 8,848 | 11,316 | 7.4 |
| 4,096 | real pair | 8,845 | 9,664 | 12,144 | 11.0 |
| 5,137 | real pair, full article | 9,151 | 10,678 | 13,219 | 13.5 |

Device total is 16,303 MiB. At 5,137 tokens the allocated, reserved, and device-used counters are all under that total. The earlier 20.6 GiB number does not recur. The step includes cached reference values, both backward passes, and an AdamW step whose state is already initialized.

The largest saving is the forced logit chunking. Attention-backend restriction is the smaller, separate saving measured on the unsplit pass.
