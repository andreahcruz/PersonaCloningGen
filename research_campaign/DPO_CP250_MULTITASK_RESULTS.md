# Checkpoint-250 multitask DPO results

Experiment `EXP-20261128-001-dpo-cp250-multitask`. One run. The frozen set has 4,000 unique eligible training-slice rows, hash `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. Sixteen validation rows stayed out. Init and reference are checkpoint 250. Learning rate 5e-7. Sequence-summed DPO. Two passes, 8,000 steps. Checkpoint 250 still matches the candidate lock. No adapter is selected from this panel.

## Training

Wall time was 31,363 seconds. Executed supervised tokens were 9,566,170. By task, both visits: complete article 6,126,090; continuation 1,885,204; opening 790,862; LinkedIn 352,478; X 411,536. Chosen documents truncated at 5,137 tokens: 12. Rejected documents truncated there: 0. Chosen spans ending in the packed end-of-turn token: 3,988. Rejected spans ending in that packed token: 4,000. The printed device memory at steps 32, 4,000, and 8,000 was 14,690, 15,292, and 14,969 MiB. The run would have stopped if shared memory was above 0.

The stored loss is pre-update. First visits already below 0.001: articles 1,572 of 1,600, continuations 590 of 600, openings 740 of 800, LinkedIn 292 of 300, and X 659 of 700. Mean first-visit loss was 0.0026, 0.0027, 0.0031, 0.0071, and 0.022 for those tasks in the same order. Second-visit mean loss was near zero for the blog tasks and LinkedIn. X second-visit mean loss was 8.2e-5, and its second-visit mean gradient norm was 0.027. Article second-visit mean gradient norm was 4.0e-7. Saturation was not uniform. X still supplied a larger gradient on the repeat visit. The optimizer update norms on that repeat visit stayed small for every task, about 7e-5 to 1.1e-4. The extra X gradient is a new signal relative to the near-zero article gradients. It is not only leftover momentum from the article steps, because the article gradients themselves had already collapsed.

Mean first-visit sequence changes, chosen then rejected, in nats: articles −11.8 and −310; continuations −8.2 and −231; openings −5.2 and −159; LinkedIn −5.9 and −208; X −8.9 and −168. Chosen sequences became less likely in every task. Rejected suppression dominates the sequence sum. Per token, the X chosen change was −3.23 against a rejected change of −2.28. The long capped rejection still dominates the sequence sum because 569 of 700 X rejections hit the 256-token generation cap, while authentic X posts have a median of 35 supervised tokens. A natural end-of-turn is a token emitted before that cap. The training pack appends an end-of-turn token to every rejected text that fits under 5,137, which all 4,000 do, including those 569 capped X responses.

Panel means at step 8,000: articles chosen −23.5 and rejected −459; continuations −16.4 and −345; openings −9.3 and −251; LinkedIn −18.2 and −287; X −8.0 and −239. The second pass continued the rejected-side move.

Hashes: step 32 `ed5f80b9d9a52dc51b62cec600bebdcf486c4d283942a410010c07e48e32d4f9`; step 1,000 `f2b545d7bbf5838e32f2b6627d882025be805908dd8832959f07f38ba0944b7b`; step 2,000 `518c9cc786cd14d782d31a986dea732ac3dd8c87c6d10b80a2a914b36582d531`; step 4,000 `29f93e77481acb1e1dc2b3ea18ca5205ad0f430e68a0f68fdfd940c956bb5875`; step 8,000 `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

## Development means

Lower style and perspective are closer to the author. Only steps 4,000 and 8,000 were generated.

| Arm | Style | First 200 | First 400 | Perspective | Topic | Words | Citations | Source | New digits | Sentence-final | Cap | End of turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pass 1 | 0.568 | 0.640 | 0.550 | 0.530 | 0.834 | 847 | 0.292 | 0.167 | 19.42 | 11/24 | 5/24 | 19/24 |
| Pass 2 | 0.540 | 0.663 | 0.564 | 0.449 | 0.814 | 771 | 0.333 | 0.083 | 18.88 | 9/24 | 4/24 | 20/24 |

Checkpoint 250 on this same panel is style 0.659, perspective 0.549, and 860 words. Pass 2 is shorter in the point estimate. The paired word difference versus checkpoint 250 is −89 [−334, +166] and includes zero. Token-cap hits are 4/24 against 6/24 for checkpoint 250. This blog panel does not establish a long-form length collapse.

## Paired comparisons

Bootstrap seed 298. An interval that includes zero is unresolved.

| Contrast | Style | Perspective |
| --- | --- | --- |
| Pass 2 minus checkpoint 250 | −0.119 [−0.240, −0.037] | −0.100 [−0.210, +0.011] |
| Pass 2 minus original 12-pair DPO | −0.051 [−0.131, +0.008] | +0.042 [−0.060, +0.144] |
| Pass 2 minus full-blog pass 1 | −0.043 [−0.083, +0.001] | +0.014 [−0.070, +0.112] |
| Pass 2 minus full-blog pass 2 | −0.045 [−0.101, +0.009] | −0.092 [−0.213, +0.026] |
| Pass 2 minus 5e-7 128-pair | −0.061 [−0.106, −0.016] | −0.018 [−0.149, +0.101] |
| Pass 2 minus 5e-6 128-pair | −0.050 [−0.095, −0.002] | −0.069 [−0.135, −0.005] |
| Pass 1 minus checkpoint 250 | −0.091 [−0.214, +0.001] | −0.019 [−0.123, +0.087] |
| Pass 2 minus pass 1 | −0.028 [−0.080, +0.025] | −0.081 [−0.225, +0.052] |

Pass 2 full style versus checkpoint 250 excludes zero and favors pass 2. Perspective versus checkpoint 250 includes zero. Style versus the original 12-pair adapter and versus both full-blog endpoints includes zero. Pass 1 style and perspective versus checkpoint 250 include zero. Pass 1 perspective versus the original adapter is +0.123 [+0.017, +0.233] and favors the original adapter.

Pass 2 minus pass 1 does not repeat the full-blog result. Perspective's point estimate is closer to the author, and the interval includes zero. The second pass is not established as a perspective degradation, and it is not established as an improvement.

Citations versus the original adapter are +0.250 [+0.042, +0.458], and versus the 5e-6 128-pair adapter the interval starts at zero. Those are secondary. No matched X, LinkedIn, opening, or continuation development panel was scored. These blog scores do not measure social-post personalization.

Checkpoint 250 stays selected.
