# Executed checkpoint-250 dataset audit

Source file `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`, SHA-256 `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922`. The trainer in `continuations/segment-006/config/worker.py` sets `trainrows=rows[:4000]` and `valrows=rows[4000:]`. `max_steps` is 250, `num_train_epochs` is 1, and `gradient_accumulation_steps` is 16. Completion record: `global_step` 250, `cumulative_examples` 4000, epoch 1.0.

## Counts

| Quantity | Count |
| --- | ---: |
| Rows in the execution file | 4,016 |
| Rows in the trainer's training slice, `rows[:4000]` | 4,000 |
| Rows in the trainer's validation slice, `rows[4000:]` | 16 |
| Eligible rows inside the training slice (`split=train` and `admission=admitted`) | 4,000 |
| Ineligible rows inside the training slice | 0 |
| Unique `document_id` values in the training slice | 4,000 |
| Unique instruction-plus-output identities in the training slice | 4,000 |
| Document ids visited more than once in the file | 0 |
| Unique `group_id` families in the training slice | 2,481 |

The reported 4,000 is the count after the 16 validation rows are held out. It is also the count of rows the trainer assigned to training. Those two sets are the same rows. The held-out suffix is `x|validation` 7 and `blog|validation` 9. Their task field is `validation`. They are excluded from preference construction.

Supervised-token field on the eligible rows, one visit each: complete article 2,047,689; continuation 603,320; opening 226,859; complete short 108,589. Those fields are the SFT dataset's own token counts. They are not the later DPO pack lengths.

## Task rows

| Source and task | Rows | Unique instructions | Chosen words min / median / p90 / max |
| --- | ---: | ---: | --- |
| Blog complete article | 1,600 | 1,584 | 51 / 726 / 1,773 / 10,557 |
| Blog continuation | 600 | 600 | 41 / 511 / 1,668 / 3,827 |
| Blog opening | 800 | 794 | 40 / 208 / 240 / 309 |
| X complete short | 700 | 1 | 12 / 21 / 48 / 760 |
| LinkedIn complete short | 300 | 1 | 50 / 134 / 443 / 579 |

Families by task: complete article 1,537; continuation 593; opening 783; complete short 949. The same family can contribute more than one task, so the task family counts sum above 2,481.

SFT visited each of the 4,000 examples once, in file order, with 16 examples accumulated into each of 250 optimizer steps. The DPO run visits each unique example twice, one pair per optimizer step. That is 8,000 steps. It preserves the unique-example task counts. It does not reproduce the SFT batch size, optimizer, learning rate, or token schedule.

## Prompts

Chat-template prompt tokens: complete article median 66, max 100; continuation median 89, max 170; opening median 73, max 107; every X prompt is 53 tokens; every LinkedIn prompt is 53 tokens.

Every continuation instruction contains `Previous section ending:`. None of the continuation outputs, and none of their first 12 words, appear inside the instruction. The rejected generator receives that instruction and does not receive the authentic continuation. The separate `input` field is empty on the sampled rows. The permitted prefix is inside the instruction.

X and LinkedIn each use one shared instruction across every row of that source. Those strings are the instructions stored in the executed file. Preference construction keeps them. It does not replace them with per-post titles. The authentic chosen text still differs by row. Rejected responses are independent samples from that shared prompt.

No training-slice `group_id`, `id`, or `source_document_id` matches a development or confirmation id in `FROZEN_EVALUATION_TOPICS.jsonl`. The 30-topic gold file was not opened.

## Preserved full-blog first pass

Both full-blog adapters remain in `experiments/EXP-20261127-007-dpo-full-blog/raw/full_blog/`. Step 1,577 hash `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95`. Step 3,154 hash `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4`. Generations and `metrics/paired.json` are unchanged.

Pass-1 development means: full style 0.5829, first-200 style 0.6452, first-400 style 0.6088, perspective 0.4342, topic 0.8590, words 869.4, citations 0.250, source overlap 0.083, new digits 20.54, sentence-final 11/24, token cap 3/24, end of turn 21/24.

Pass-1 perspective minus checkpoint 250 is -0.115 [-0.212, -0.024]. Pass-2 minus pass 1 on perspective is +0.106 [+0.026, +0.203]. Pass-1 full style minus checkpoint 250 is -0.076 [-0.194, +0.005]. The first-pass adapter stays a selection candidate. It is not promoted. Extra training on the second pass is not treated as a reason to prefer that endpoint.

## Rejection budgets for the multitask set

Same pinned base, temperature 0.7, top-p 0.9, repetition penalty 1.15. New-token caps differ by task because the authentic lengths differ:

| Task | New-token cap |
| --- | ---: |
| Complete article | 768 |
| Opening | 384 |
| Continuation | 1,024 |
| X post | 256 |
| LinkedIn post | 512 |

Complete-article rejections already stored for the full-blog run are reused only when the prompt and the chosen text match exactly. Openings, continuations, and social posts are generated. Quality floors: 40 words for articles and continuations, 30 words for openings and LinkedIn, 8 words for X posts, plus a letter and a rejection that is not the chosen text. One retry uses the seed plus 1,000,003. Development scores are not a filter.
