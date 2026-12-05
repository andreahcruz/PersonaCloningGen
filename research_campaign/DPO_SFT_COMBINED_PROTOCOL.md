# Combined DPO and SFT protocol

Experiment `EXP-20261127-004-dpo-sft-combined`. Exactly one new training run. The scaling campaign is planned and not executed. Checkpoint 250 stays selected. The original 896-token DPO adapter stays a competing candidate. No adapter is promoted.

## Objective

`loss = loss_dpo + lambda * loss_sft`

`loss_dpo` is sequence-summed DPO with beta 0.1 and a frozen checkpoint-250 reference. `loss_sft` is the negative chosen-completion log probability divided by the number of supervised chosen tokens, including the end-of-turn token and excluding the prompt. The rejected response is not in the SFT term. Length normalization is not combined with this loss.

The matched control is `EXP-20261126-007-dpo-full-document`, arm `full_5137`: the same 12 pairs, the same order, ceiling 5137, AdamW at 5e-6, 24 steps, one pair per step, each pair twice, dropout 0.

## Coefficient

Before any optimizer step, each pair is run at initialization, where the DPO margin is zero. The DPO gradient is `-0.05` times the chosen-logprob gradient plus `0.05` times the rejected-logprob gradient. The SFT gradient is the chosen-logprob gradient divided by `-N_chosen`. The 12 pair gradients are summed with no clipping. `lambda` is `0.25 * ||sum g_dpo|| / ||sum g_sft||`. It is then held fixed. There is no sweep and no later adjustment. If either summed norm is non-finite or the SFT norm is below `1e-8`, training stops.

## Checks

A disposable CPU model checks that the combined parameter gradient equals the DPO gradient plus `lambda` times the SFT gradient. The tokenizer check confirms prompt masking, completion counts, and end-of-turn supervision against the stored full-document lengths. The historical 1e-3 and 0.01 gradient gates stay failed.

## Evaluation

Primary comparison: combined step 24 minus full-document step 24 on the 24 development titles. Step 12 is secondary. Also report unmodified Llama, checkpoint 250, the original 896-token DPO adapter, and length-normalized step 24. October Relabeled SFT is included only if a stored comparison uses this generation contract. Sentence-final punctuation stays descriptive. The Qwen judge is not a gate.
