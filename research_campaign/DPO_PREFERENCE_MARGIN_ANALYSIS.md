# DPO preference-margin analysis

The two replays are `experiments/EXP-20261126-002-dpo-reproducibility`. Seeds 299 and 301 used the original 12 base-rejection triples, checkpoint 250 as the initial policy and the frozen reference, beta 0.1, and a constant learning rate of 5e-6 for 24 steps. This is a description of that objective. It does not select a checkpoint. Checkpoint 250 stays selected.

## The two seeds are not independent replications

Adapter directory hashes and optimizer-state hashes match at steps 6, 12, 18, and 24. The 12-pair log probabilities match at every saved step. The step logs differ in the seed label, GPU memory, and step time. The saved RNG files differ, and nothing in this configuration consumes that RNG: LoRA dropout is 0, the pair order is fixed, and training does not sample tokens.

The replay is deterministic across these two seeds. It is not a bit-identical copy of the November 24 adapter. The original safetensors SHA-256 is `bda6e12e24fbe8ab4cf2414661d2248d7d1b484a206ea58db0c3d234b6809d8b`. The replay safetensors SHA-256 is `ccac208908e29e37dc91478308819145cd36e9ff8f9bdc3d2c0efbbb9edb913a`. The largest absolute weight difference is 5.33e-5. Step 1 still matches the archived record exactly: gradient norm 108.65106201171875, chosen log probability −909.9801635742188, rejected log probability −700.9080810546875. The final training loss is 1.66e-9, against the archived 1.42e-9.

A fresh reference pass matched the archived cache on all 12 pairs, with no mismatches. At initialization, policy and reference log probabilities match. Checkpoint 250’s safetensors hash was unchanged after both runs.

## Where the margin comes from

The preference margin is beta times the difference between the chosen and rejected sequence-log-probability gaps from the frozen reference. At step 0 the mean margin on all 12 pairs is 0. Loss on the first step is 0.693, which is −log(0.5).

Mean change from initialization, over the 12 pairs:

| Step | Chosen log probability | Rejected log probability | Chosen per token | Rejected per token | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 6 | +6.5 | −93.1 | +0.011 | −0.138 | 10.0 |
| 12 | +10.5 | −182.6 | +0.017 | −0.268 | 19.3 |
| 18 | +12.3 | −229.9 | +0.020 | −0.337 | 24.2 |
| 24 | +13.8 | −255.5 | +0.022 | −0.375 | 26.9 |

By step 6, every pair has a positive margin and every rejected completion has a lower log probability than the reference. Chosen log probability is higher on 7 of the 12 pairs at step 24 and not higher on the other 5. The per-token means move in the same direction as the sequence sums, so the rejected drop is not only a long-completion artifact. `blog:236` is the largest single rejected drop between its two training visits.

The margin grows because both sides move, and the rejected completion becomes much less likely than the chosen completion becomes more likely. Most of that separation is in the first 12 steps. The mean margin rises by 2.7 from step 18 to step 24. The training loss is already near zero well before step 24. That is a fit to these 12 truncated pairs. It is not evidence that a later checkpoint is better on the development panel, and this phase does not promote one.
