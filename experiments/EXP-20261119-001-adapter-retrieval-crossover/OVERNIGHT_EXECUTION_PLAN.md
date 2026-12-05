# Overnight execution plan

Experiment: `EXP-20261119-001-adapter-retrieval-crossover`. Written before the screening generations are scored. Checkpoint 250 is the reference arm, not the assumed winner.

## What this run does

Compare four models on 12 new validation-owned blog topics, with retrieval off and with the same frozen train-only dense passages. Then confirm checkpoint 250 and up to two shortlisted adapters on 24 further topics. Do not train, do not deploy, and do not open `FROZEN_TEST_SAMPLE.jsonl`.

## Arms and hashes

| Arm | Weights | SHA-256 of `adapter_model.safetensors` |
| --- | --- | --- |
| base | pinned `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, no adapter | n/a |
| checkpoint_250 | `EXP-20261111-010` segment-006 `adapter/checkpoint-250` | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |
| seed_43 | `EXP-20261118-003` `adapter/checkpoint-250` | `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd` |
| blog_215 | `EXP-20261118-001` `adapter/checkpoint-215` | `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702` |

The seed-43 hash is the experiment manifest hash. The request transcribed `9f9` where the manifest has `9f7`. Generation refuses to start an arm whose file hash differs.

Step 429 (`bf5e7cc31760da17dbb1b09a47611a2a6eb369d42ff45eebbe96c80f8adc6d26`) is optional and is not in the primary 96. It runs only if confirmation A versus B has finished and time remains. The all-blog adapter `eff78847…` is excluded because that file contains validation and test blogs as training text.

## Decoding contract

Temperature 0.7, top-p 0.9, repetition penalty 1.15, maximum 2,008 new tokens, chat template, no extra system message. The same topic seed is used for every arm and condition. Screening seeds are `11000 + index`. Confirmation seeds are `12000 + index`. Context window for this run is 8,192 so the evidence block plus 2,008 new tokens fits. Prior pilots used a 4,096 window and are not reused.

Condition A is the one-line instruction: `Write a blog post in the style of Jason Lemkin about: {title}`.

Condition B keeps that line and appends a fixed “Notes” block from `FROZEN_RETRIEVAL_EVIDENCE.jsonl`, plus one sentence telling the model not to copy and not to invent numbers, names, or links absent from the notes or the topic. That sentence is a prompt difference from A and is recorded as such.

## Frozen selection rule

Applied only after screening scores exist. Not revised after confirmation starts.

A non-baseline arm is eligible if both are true:

1. Its topic-mean full-draft October style distance is no more than 0.05 worse than checkpoint 250 on retrieval-off and on retrieval-on. Lower distance is closer.
2. Its rate of drafts with at least one unsupported URL or @-handle is no more than 0.10 higher than checkpoint 250 on retrieval-on.

Eligible arms are ordered by retrieval-on full-draft style. At most two advance. If none are eligible, the closest non-baseline arm on retrieval-on style still advances and is labeled as failing the gate. Checkpoint 250 always stays in confirmation.

A 12-topic advantage is a screening observation. An interval that includes zero and is wider than ±0.05 is “not demonstrated,” not equivalence. No adapter is promoted from this run.

## What is skipped on purpose

LightRAG and PersonaRAG are not substituted for the v1 dense index. Style-exemplar retrieval is not implemented in the scored pipeline. If confirmation A versus B finishes inside the wall clock, condition C uses two frozen train-only excerpts that are identical for every confirmation topic and family-disjoint from those topics. If that cannot be done safely in the remaining time, C is skipped and the report says so.

## Stop rules

Stop after the planned stages, or at about eight hours, whichever comes first. Resume by skipping `(arm, prompt_id, condition)` keys already in `raw/generations.jsonl`. Do not launch a second GPU job.
