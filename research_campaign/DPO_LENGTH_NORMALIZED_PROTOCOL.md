# Length-normalized DPO protocol

Experiment `EXP-20261127-003-dpo-length-normalized`. Exactly one new training run. The termination branch is closed. Checkpoint 250 stays selected. No adapter is promoted.

## Hypothesis

Sequence-summed DPO can give a longer completion a larger margin even when the per-token change is similar. That is a hypothesis about the objective, not a claim that length caused the earlier results. This run asks whether dividing each sequence delta by its supervised length, then rescaling by one frozen typical length, is a more useful personalization signal than the matched full-document sum.

## Matched control

The control is `EXP-20261126-007-dpo-full-document`, arm `full_5137`. It is not retrained.

- Pairs: `experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl`, order `blog:3`, `blog:236`, `blog:460`, `blog:679`, `blog:929`, `blog:1198`, `blog:1565`, `blog:1842`, `blog:2189`, `blog:2527`, `blog:2850`, `blog:3146`.
- Initial policy and frozen reference: checkpoint 250.
- Ceiling: 5137 tokens. Every chosen article keeps its end-of-turn token.
- Rejected responses: the stored base-model generations. They are not regenerated.
- Beta 0.1. AdamW at a constant 5e-6. Twenty-four steps, one pair per step, each pair twice. Dropout 0. LoRA from checkpoint 250. Chunked sequence-summed loss.

## Objective

`delta` is the policy sequence log probability minus the reference sequence log probability. `N` counts supervised completion tokens, including the end-of-turn token, and excludes the prompt. `L0` is the median of the 24 supervised lengths on these 12 pairs. It is computed once and then held fixed. With an even count, the median is the mean of the two central lengths.

`margin = 0.1 * L0 * (delta_chosen / N_chosen - delta_rejected / N_rejected)`

`loss = -logsigmoid(margin)`

The backward weights are `-sigmoid(-margin) * 0.1 * L0 / N_chosen` and `+sigmoid(-margin) * 0.1 * L0 / N_rejected`. Dividing only the logged loss is not this objective. When `N_chosen = N_rejected = L0`, the margin and the weights match sequence-summed DPO. Otherwise they do not. This is not a claim of identity with standard DPO or with another published algorithm.

## Checks before training

A disposable CPU check covers equal lengths, unequal lengths, a zero margin, the end-of-turn count, and the prompt mask. The analytical coefficient must match autograd. Training refuses to start without that record. The earlier 1e-3 and 0.01 standard-DPO gradient gates stay failed.

## Evaluation, declared before scores exist

Primary comparison: length-normalized step 24 minus full-document step 24, on the 24 development titles, for full style and perspective. Step 12 is secondary. Also report checkpoint 250, the original 896-token DPO adapter, and unmodified Llama. Lower style and perspective scores are closer to the reference.

Subgroups, fixed before looking at the new drafts:

- `dear_saastr` versus `conventional`, using the frozen topic stratum.
- Short versus long titles, split at the median word count of the existing checkpoint 250 development drafts.
- Token-cap versus end-of-turn stops, descriptive only.

The existing termination-prefix diagnostic may be repeated. No new termination pairs are built. The Qwen judge is not a gate. Sentence-final punctuation stays descriptive.
