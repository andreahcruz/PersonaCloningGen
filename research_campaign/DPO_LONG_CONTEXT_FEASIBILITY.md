# Long-context feasibility

Checkpoint 250 was trained with a 16,384-token ceiling, 4-bit NF4 weights, bfloat16 compute, and gradient checkpointing. Its canonical builder refuses to truncate a document that fits. The DPO pilot hardcodes 896. Nothing in that trainer records a failed longer allocation. The original DPO peak was 11.7 GiB while the reference model stayed loaded, and about 7.9 GiB after the reference pass was cached and released. The 896 limit is a conservative pilot setting, not the checkpoint-250 length and not a measured hardware maximum.

The same memory tools transfer to DPO: 4-bit loading, gradient checkpointing, a cached reference log probability instead of a second model, and a split backward that applies the chosen and rejected halves of the DPO gradient separately. At 896, on `blog:236` and its base rejection, the split gradient matched the joint gradient with a maximum absolute difference of 0. The loss was 0.693147, the initialization value. The adapter weights did not change. No adapter was saved.

| Ceiling | Chosen tokens actually used | Peak allocated | Seconds | Gradient |
| ---: | ---: | ---: | ---: | --- |
| 896 | 896 | 7.7 GiB | 6 | finite, matches the split gradient |
| 2,048 | 2,048 | 9.3 GiB | 10 | finite, matches the split gradient |
| 4,096 | 4,096 | 15.5 GiB | 311 | finite, matches the split gradient |
| 8,192 | 5,137, the whole article | 20.6 GiB | 368 | finite, matches the split gradient |

The card has 16 GiB. The 4,096 pass sat on that ceiling and was about thirty times slower than 2,048. The full article allocated 20.6 GiB, so that pass used shared memory beyond the card. A 16,384 test was not run. Every current chosen article is shorter than 8,192, and the longest backward that stayed inside the card with a normal step time is 2,048 tokens.

The maximum useful demonstrated length is 2,048. The full 5,137-token article completed a correct backward pass, and it is not a practical training length on this GPU.
