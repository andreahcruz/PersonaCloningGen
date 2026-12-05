# 128-pair training dynamics

Experiment `EXP-20261127-005-dpo-scale-128`. Standard sequence-summed DPO. No SFT term and no length normalization. Policy and reference started as checkpoint 250, and the init gap on the no-gradient path was 0. Reference caching took 206 seconds. The optimizer then ran 256 steps, two shuffled passes, in 1,534 seconds including the full-panel measurements. Mean step time was 3.78 seconds. The run executed 490,118 supervised completion tokens. Peak allocated memory was 11,599 MiB. Device memory peaked at 15,813 MiB. Shared memory stayed 0. Every gradient was finite. Checkpoint 250 was unchanged. Final adapter L1 from initialization was 1,550. Step 256 hash `4cbc31d6bd6ad2151f6bb25cf07131683507df3166e9848db3b638314843e815`.

## Loss saturates before the dataset is seen

Step 1 loss was 0.693 at a zero margin. The on-step loss fell below 0.001 at step 6 and stayed there. Pass 1 mean loss was 0.007 because the first five steps still had loss. Pass 2 mean loss was 0. The on-step preference was positive on 127 of 128 first-pass steps and on all 128 second-pass steps. The one non-positive first step was the opening pair, whose margin was exactly 0.

The same near-zero loss seen on the original 12 pairs appears here, and it appears while most pairs are still on their first visit. After a handful of updates, a new pair already has a large positive margin before it is trained. The second pass does not revive the loss.

## Panel log probabilities

Deltas are sequence log probabilities in nats relative to checkpoint 250.

| Step | Chosen delta | Rejected delta | Standard margin | Panel accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0 | 0.0 | 0.0 | 0/128 |
| 32 | -11.2 | -275.1 | 26.4 | 128/128 |
| 128 | -12.1 | -288.7 | 27.7 | 128/128 |
| 256 | -12.1 | -288.4 | 27.6 | 128/128 |

Mean per-token log probability moved from -2.049 to -2.058 on chosen articles and from -1.425 to -1.868 on rejected articles. The margin is rejected suppression. Chosen sequences became slightly less likely, not more likely. From step 32 to step 256 the panel barely moves. The second pass and the extra 128 steps do not add a distinct preference update on these pairs.

The matched 12-pair full-document adapter, at its own step 24, had chosen delta +23.9 and rejected delta -250.8. Both runs are rejected-dominated. The 128-pair run does not add chosen-side reinforcement. Its rejected suppression is larger, and its chosen side goes the other way.

Loss is not an article-quality score. The development comparison is separate.
