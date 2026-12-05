# Length-normalized objective validation

The check ran before training, on disposable CPU scalars and the project tokenizer. It did not update checkpoint 250 or the full-document adapter. The earlier standard-DPO gradient gates stay failed: absolute gradient 1e-3, and relative L2 0.01.

## Frozen scale

The 12 full-document pairs have 24 supervised completion lengths. Every length includes the end-of-turn token. None is truncated. The sorted central pair is 684 and 686, so `L0` is 685. That value was held fixed. The longest chosen completion is `blog:236` at 5062 tokens. Its rejection is 713.

The prompt mask sets labels before the completion to ignore. After the causal shift, the number of supervised targets equals the completion length, including the end-of-turn token. Those counts match the stored full-document exposure file.

## Analytical gradients

The training weight on the chosen sequence log probability is `-sigmoid(-margin) * 0.1 * 685 / N_chosen`. The rejected weight is the positive counterpart with `N_rejected`. Autograd matched those coefficients with a gap of 0 on every case.

| Case | Result |
| --- | --- |
| `N_chosen = N_rejected = L0` | Margin and gradient match sequence-summed DPO. |
| Equal lengths of 400, not equal to 685 | Margin and gradient are the standard values scaled by `685/400`. They do not match unscaled DPO. |
| Lengths 5062 and 713 | Autograd matches the length-dependent coefficients. The gradient does not match unscaled DPO. |
| Zero sequence delta, unequal lengths | Loss is `log(2)`. The margin is 0, which matches standard DPO, but the gradient coefficients still differ because they are divided by length. |

A zero displayed margin is therefore not proof that the update matches standard DPO.

## Initialization

Fresh reference log probabilities on checkpoint 250 matched the stored full-document reference file with a maximum gap of 0. A second policy pass matched the reference with a gap of 0. Training used those references and the length-dependent weights above. The logged loss is the normalized loss. The standard margin is recorded and is not the optimized quantity.

The chunked backward path is the same implementation whose eager-gradient comparison previously failed. This validation does not reopen that comparison. It checks the scalar coefficients that multiply the sequence log probability.
