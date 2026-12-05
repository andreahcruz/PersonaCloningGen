# Training data lineage

Audit date: 2026-12-02. No weights were updated. Pass 2 was re-hashed and matches `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

A row is one training example. A source is one admitted document. A duplicate family is a `group_id`. Several rows can share one source: a complete article, its opening, its continuation, and a retrieval-conditioned variant are four rows from one family.

## A. Relabeled QLoRA

Verified from `experiments/EXP-20261003-005-relabel-qlora/manifest.yaml` and a line count of `experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl`.

| Item | Value | Status |
| --- | --- | --- |
| Start | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` | manifest |
| Dataset | the jsonl above, sha256 `1231835ecc5dcb608fefa0357d325affb2afbdc3aeade2a63b1dc42b2920897b` | manifest |
| Construction | relabel continuations; roles `unchanged` 15,062, `continuation` 8,993, `opening` 2,490 | counted this audit |
| Rows | 26,545 | counted |
| Unique file and line | 18,101 | counted |
| Unique file, line, and role | 20,083 | counted |
| Media rows | X 13,993, blog 11,551, LinkedIn 957, YouTube 44 | counted |
| Configured epochs | 2 | manifest |
| Recorded best step | 2,674, eval loss 1.3316, train loss 1.797 | manifest |
| Effective batch | 1 × gradient accumulation 16 | manifest |
| Sequence limit | 512 | manifest |
| Learning rate | 1e-4, AdamW 8-bit, seed 42 | manifest |
| Adapter | r=16, alpha=32, saved at `host_finetune/output/lemkin_lora_relabel` | manifest |
| Loss | supervised fine-tuning; the manifest does not state the normalization | not recovered |
| Duration | not in the manifest | not recovered |

The file has no split field, so 26,545 is the constructed file, not a confirmed train-only count. Two configured epochs of 26,545 rows at batch 16 would be about 3,318 optimizer steps. The recorded best step is 2,674, so this audit does not claim that every row was visited twice.

`experiments/EXP-20261003-001-complete-source-sft` is a preparation record. Its processed hash is `1cb090c1a0249ee7bd9d2436f9144e6a08eaac1bdcdeff80ae7acb7627d0858d`. It is not a second trained adapter recovered in this audit.

## B. Historical multitask SFT, checkpoint 250

Verified from `experiments/EXP-20261111-010-multitask-training/metrics/executed_audit.json`, `config/environment.json`, `config/stage.py`, and `continuations/segment-006/adapter/checkpoint-250/trainer_state.json`.

| Item | Value |
| --- | --- |
| Start | fresh LoRA on the pinned base |
| Execution file | `config/execution_dataset.jsonl`, sha256 `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922` |
| Eligible train rows | 4,000, plus 16 excluded validation rows |
| Unique eligible document ids | 4,000 |
| Unique source ids | 2,630. The same blog supplies the article, opening, and continuation rows |
| Tasks | complete article 1,600, continuation 600, opening 800, complete short 1,000 |
| By source | blog article 1,600, blog continuation 600, blog opening 800, X 700, LinkedIn 300 |
| Families | article 1,537, continuation 593, opening 783, complete short 949 |
| Visits | 1 per eligible row. Trainer state epoch is 1.0 and global step is 250 |
| Optimizer steps | 250 |
| Effective batch | 1 × accumulation 16 |
| Supervised tokens | 2,986,457 (article 2,047,689, continuation 603,320, opening 226,859, short 108,589) |
| Sequence limit | 16,384 in `environment.json` |
| Learning rate | 1e-4, warmup 8 steps, AdamW 8-bit |
| Adapter | r=16, alpha=32, dropout 0 |
| Loss | supervised-token normalization over each 16-example window, as recorded in `stage.py` |
| Order | frozen sequential plan, no shuffle and no second epoch |
| Duration | not stored. `max_runtime_seconds` 1,800 is a cap. `num_input_tokens_seen` is 0 in the state file and is not used |

Final logged training loss at step 250 is 1.976. Eval loss moved from 2.880 to 2.704. Instructions are generic style prompts. Social prompts do not name a topic.

## C and D. Historical multitask DPO, passes 1 and 2

Verified from `experiments/EXP-20261128-001-dpo-cp250-multitask`. This is separate from the blog-only DPO in `experiments/EXP-20261127-007-dpo-full-blog` (1,577 pairs, 3,154 steps, pair hash `10e0fe581cd0e97bd6aa74323240063f3ba2336a44bc053905faa6109e2977fd`).

| Item | Value |
| --- | --- |
| Start | checkpoint 250 |
| Pairs | 4,000 eligible, sha256 `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e` |
| Visits | two passes, seeds 2984000 and 2984001 |
| Steps | pass 1 ends at 4,000; pass 2 ends at 8,000 |
| Learning rate | 5e-7 |
| Beta | 0.1 |
| Objective | sequence-summed DPO, ceiling 5,137 |
| Pass 1 hash | `29f93e77481acb1e1dc2b3ea18ca5205ad0f430e68a0f68fdfd940c956bb5875` |
| Pass 2 hash | `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, rechecked this audit |
| Duration | not remeasured from the step log in this audit |

Twelve chosen documents were truncated at the ceiling without an end token. Many X rejections were generated into a 256-token cap and then accepted because they still fit under 5,137.

## E. Fresh joint SFT through step 120

Verified from `experiments/EXP-20261201-006-targeted-joint`. The adapter started as a new LoRA. It was not initialized from pass 2.

| Item | Value |
| --- | --- |
| Dataset | `raw/joint.jsonl`, newline-normalized sha256 `6cce97641c6808c1f6ebe7356e713ce607b59479d67adf369aea12e937cdc294` |
| Packed rows | 5,778. Holdout 24 |
| Dropped over 2,048 | continuation 87, complete article 283, holdout-group 88 |
| Visits | 180 steps × 4 = 720 |
| Unique rows visited | 624, reconstructed by replaying `schedule()` on `metrics/packed_2048.pkl` with seed 29868. The step log does not store row ids |
| Learning rate | cosine from 1e-4 to 1e-5, 3% warmup. Step 1 logged 2e-5 |
| Sequence limit | 2,048 |
| Loss | token mean over the four microbatches |
| Step time | 1,110.4 seconds summed from `metrics/train.jsonl` |
| Saved hashes | step 60 `c70d13d8…`, step 120 `8a5b02cc…`, step 180 `1cb22bcc…` |

The 180-step run is a with-replacement sample, not an epoch. Social topic rows in that curriculum were almost absent: the topic counts were LinkedIn 53 and X 1.

## F. Coverage SFT, 14,525 rows

Verified this audit from `raw/coverage_curriculum.jsonl`, `metrics/coverage_packed.pkl`, `metrics/coverage_s2048.jsonl`, and `config/train_coverage.py`. The curriculum hash is `bf25b2f203d78be2e857fbfd78bbe625393b49c9cd11af9eeb9a6542420351bc`.

| Item | Value |
| --- | --- |
| Start | joint SFT step 120 only |
| Built rows | 14,547 |
| Packed and visited | 14,525 unique ids, one visit each |
| Dropped over 2,048 | 22 |
| Source groups | 9,360 |
| Optimizer steps | 3,632. The last step has one example |
| Effective batch | 4 |
| Supervised tokens | 3,490,389 |
| Prompt tokens | 993,656 |
| Sequence limit | 2,048 |
| Learning rate | 2e-5, cosine to 2e-6, warmup `int(3632 * 0.03)` = 108 steps |
| Adapter | the step-120 LoRA, r=16, alpha=32, dropout 0 |
| Loss | sum of assistant-token losses, including the end token, divided by the step's supervised-token count |
| Order | pool exhaustion. See the exposure audit |
| Duration | shell elapsed 8,042 seconds. Summed step time 8,005 seconds |

## G. Latest DPO, 579 steps

| Item | Value |
| --- | --- |
| Start | coverage step 3,632 |
| Constructed pairs | 580 in `raw/preference_pairs.jsonl` |
| Optimizer steps | 579. One pair did not fit the 2,048 pack. That pair's id was not written to a separate exclusion file |
| Learning rate | 5e-7, constant, no scheduler |
| Beta | 0.1 |
| Reference | log probabilities of the same step-3,632 adapter, computed before the update |
| Order | file order after the builder shuffle. The file begins with `x_overlong` and ends with `figures_changed` |
| Duration | shell elapsed 1,936 seconds |
| Objective | the memory-safe DPO backward in `config/train_dpo.py`. Weight decay 0 |

## What the coverage curriculum contains

Of 2,630 unique execution-dataset source ids, 2,432 also appear in the coverage curriculum and 198 do not. Coverage adds 7,830 source ids that are not in the execution file. Those are mostly the X and LinkedIn posts outside the old 700/300 sample.

Eligible admitted documents after the frozen-group, holdout, and length filters are blog 1,601, X 8,345, and LinkedIn 446. Of those, 143 blogs and 164 X posts have no coverage row. Every eligible LinkedIn post has a coverage row. Sixty-seven execution source ids did not join to an admitted document id, so part of the 198-source gap is a join gap.

The curriculum is the joint rows that fit in 2,048 tokens, plus the eligible social persona rows that were outside that joint sample, plus topic, dense, and realization variants. It is not a copy of every eligible blog. Long articles that did not fit, and that also have no surviving opening or continuation row, are absent.

Overlap detail is in `TRAINING_SOURCE_OVERLAP.csv`. The medium and task breakdown is in `COVERAGE_CURRICULUM_BREAKDOWN.csv`.
