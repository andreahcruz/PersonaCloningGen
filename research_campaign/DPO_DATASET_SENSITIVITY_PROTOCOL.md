# DPO dataset-sensitivity protocol

Written before the new preference datasets are frozen and before any new optimizer step. Checkpoint 250 stays selected. No adapter is promoted.

## Preserved evidence

`EXP-20261126-002-dpo-reproducibility` is one deterministic replay. Seeds 299 and 301 produced the same weights because dropout is 0, pair order is fixed, and training does not sample tokens. It is not two independent replications. Its checkpoints stay in place.

Checkpoint 250 safetensors SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` and the original DPO directory SHA-256 `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` are not modified.

The 24 confirmation topics and the 32-topic test stay consumed. Their ids and family ids are used only as an exclusion list so those families are not preference sources. They are not generated or scored.

## Step 12 on the full development panel

The existing replay step-12 adapter is scored on all 24 development titles. Drafts already stored for `development:00` through `development:07` are reused when the adapter hash, instruction, topic seed, and decoding match. The other 16 titles are generated under the locked contract. Comparators are checkpoint 250, the original 12-pair adapter, and replay step 24, reused from the deterministic-replay generations on the same contract. The comparison is exploratory.

## Two new 12-pair datasets

The original set is 2 title-prefixed Dear SaaStr articles and 10 conventional articles, in this order: `blog:3`, `blog:236`, `blog:460`, `blog:679`, `blog:929`, `blog:1198`, `blog:1565`, `blog:1842`, `blog:2189`, `blog:2527`, `blog:2850`, `blog:3146`. Chosen lengths are 325, 3975, 991, 617, 526, 488, 370, 625, 826, 486, 335, and 556 words. `blog:2189` is conventional by title and opens as a Dear SaaStr answer in the body. Format for matching uses the title prefix only.

Eligible pool, in `train_sequences.jsonl` order: train-split blogs, at least 120 words, no guest-post title, and not the original 12 ids, their family ids, `blog:1`, or any development, confirmation, or 32-topic-test id or family. Development scores are not an input.

For each original article, in that order, the next dataset takes one unused article of the same title format:

- If any candidate is within `max(100, 0.20 × target words)`, take the highest title-token overlap, then the closest word count, then the earliest file order.
- Otherwise take the closest word count, then the earliest file order.

Title tokens are lowercase words longer than two characters, excluding dear, saastr, and, the, for, from, with, your, you. Dataset A is this pass. Dataset B is the same pass after dataset A is removed. Each slot also stores two alternates from the pool that remains after both sets are chosen. An alternate is used only if the pinned-base rejection is empty, shorter than 40 words, has topic coverage below 0.15, copies the chosen article, or contains no letters. The swap is recorded. The sets are frozen before training.

Rejected text is a pinned-base generation: the one-line title instruction, chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, 768 new tokens, and seed `298 + slot`. Chosen text is the authentic article. No factual-equivalence filter is applied.

## Training

Each frozen set is trained with the EXP-20261124-001 recipe: checkpoint 250 as the initial policy and the frozen reference, beta 0.1, AdamW at a constant 5e-6 with library default weight decay, batch 1, no accumulation, no warmup, length 896, completion-only masking, gradient clip 1.0, LoRA r 16, alpha 32, dropout 0, and 24 steps in frozen pair order. No training seed is added. Checkpoints, optimizer state, and reference log probabilities are saved at steps 6, 12, 18, and 24.

## Evaluation and stop

Development titles only. Arms: checkpoint 250, original DPO, replay steps 12 and 24, and each new dataset at steps 12 and 24. October distances stay unchanged. Two datasets are a limited sensitivity check. No beta sweep, learning-rate sweep, larger set, content-matched set, relabeled negative, retrieval, or persona run is started.
