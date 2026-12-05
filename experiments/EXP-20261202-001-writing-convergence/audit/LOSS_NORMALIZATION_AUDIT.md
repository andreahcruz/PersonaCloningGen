# Loss normalization

The coverage objective was not changed.

## What is averaged

`token_sum` in `config/train_coverage.py` computes cross-entropy on the shifted labels and sums the positions from `prompt_len - 1` through the end of the sequence. Those positions are the assistant response plus the end token `128009`. Prompt tokens before that index are masked.

Each microbatch contributes `piece / planned`, where `planned` is the sum of supervised tokens in the optimizer step. Four microbatches are accumulated, except the final step, which has the one leftover example. The logged loss is that same ratio.

The normalization is therefore a mean per supervised token across the optimizer update. It is not a mean per example, and it is not a mean per microbatch.

## What that does to short and long rows

A blog whose supervised length is about 978 tokens contributes about twenty times the gradient weight of an X post whose supervised length is about 48 tokens, when they fall in the same step. Each token of the short post has the same weight as each token of the blog. The short post has fewer tokens, so it moves the update less.

Example counts and token counts answer different questions. X is 68.22% of rows and 13.74% of supervised tokens. Blogs are 13.50% of rows and 54.93% of supervised tokens. Under this loss, the token share is the effective optimization share.

Packing is one example per forward. There is no cross-example sequence packing. Gradient accumulation does not rebalance examples; it only averages them by token.

## Multitask balance

While a step contains one blog and one X post, the blog dominates that step's gradient. In the last quarter, a step contains only short posts, so those tokens finally have the whole update, at a learning rate near 2e-6. The late loss increase is consistent with switching the token mixture to short posts. It should not be read as a comparable regression on the earlier long-form loss.

Assistant-response masking and end-token supervision are both present. Training-example counts do not represent effective exposure. Supervised-token counts do, within a step, and only together with the learning rate at that step.
