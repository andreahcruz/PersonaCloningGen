# Historical SFT that reached checkpoint 250

The saved run is `experiments/EXP-20261111-010-multitask-training/continuations/segment-006`. Its final adapter is checkpoint 250. The training arguments are a fresh-adapter SFT recipe, not the later DPO recipe.

| Control | Value |
|---|---|
| Learning rate | 1e-4, cosine, warmup ratio 0.03 |
| Optimizer | AdamW 8-bit, weight decay 0.01, gradient clip 0.3 |
| Batch | 1 example, accumulation 16 |
| Sequence ceiling | 16,384 |
| Precision | bfloat16, gradient checkpointing on |
| Steps in this segment | 101 through 250 |
| Examples in this segment | 2,400 |
| Examples inherited from earlier segments | 1,600 |
| Cumulative supervised tokens | 2,986,457 |

This segment's 2,400 examples were 960 complete blogs (1,216,728 supervised tokens), 480 openings (136,711), 360 continuations (341,917), and 600 short social posts (68,197). Sources were 1,800 blog rows, 420 X rows, and 180 LinkedIn rows. Two hundred four examples were longer than 2,048 tokens. The longest was 13,494. There is no fact-extraction task, no counterfactual task, and no distractor task in the log.

The final learning rate in the log is about 1.7e-8, which is the cosine floor after the 1e-4 start. Eval loss in the continuation state moved from 2.880 at the first recorded check to 2.704 at step 250. That is a loss trajectory, not an instruction-following measurement.

Saved checkpoints still present from this segment include steps 200, 225, and 250. The log also names steps 125, 150, and 175. An earlier `adapter/checkpoint-50` and `segment-003/adapter/checkpoint-100` are separate directories. The base model and checkpoint 250 are the pair already compared on Vesper Lane: the base model stated the supplied ARR, and checkpoint 250 replaced it. That places the gap no later than step 250. It does not identify which earlier step created it, and it does not prove the blog examples were the cause. The curriculum those steps used had no required-fact supervision, so a context failure at the end of that curriculum is consistent with the data and is not a causal proof.

Pass 2 was later trained from checkpoint 250 with preference pairs. DEC-040 found that pass 2 kept the gap. The new campaign does not continue either adapter.
