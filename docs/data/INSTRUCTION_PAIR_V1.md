# FT-INST-01 — Instruction pair v1

Preparation IMPLEMENTED and TESTED. No training or model evaluation. Branch codex/ft-inst-01.

## Construction

build_sft_from_cleaned_sources.py uses explicit titles or the first 120 body characters as topics, chunks targets, and retains source_file/source_line. canonical_fit can shorten topics, merge lead-ins and split targets to budget. relabel_continuations preserves targets, relabels first fragments as openings and later fragments as continuations, and retains group ownership. llama_chat_format applies the saved chat template; finetune uses assistant-only loss. compare_adapters requests full posts/talks, leaving a deployment scope mismatch.

This derivative uses only stored blog publication titles, never a summary of the target. Existing task types and previous-section endings are preserved. Previous-source context is legitimate continuation conditioning; copying the current answer prefix into a topic is unintended leakage. The prefix detector checks the first 12 words when at least eight exist, casefolded with whitespace collapsed. Title/headline repetitions are conservatively quarantined for review. All corrected prompts pass this detector, including standalone prompts. This is a lexical safeguard, not an exhaustive semantic-leakage guarantee.

Audience, thesis, key points and desired length remain null because reliable independent metadata is unavailable. No author stance or new length requirement is invented. Social/transcript records require reviewed independent topics. Both arms use the identical admitted subset, unchanged target text, unchanged task scope, unchanged source weighting within that subset, and unchanged split/group ownership. This blog-only subset differs from full Relabel and cannot establish social-media improvements. Existing source attribution flags are not resolved by instruction correction.

## Counts and exclusions

| Split:source:task | Original | Each arm |
|---|---:|---:|
| test:blog:continuation | 463 | 463 |
| test:blog:opening | 383 | 325 |
| test:blog:unchanged | 207 | 173 |
| test:linkedin:continuation | 4 | 0 |
| test:linkedin:opening | 4 | 0 |
| test:linkedin:unchanged | 115 | 0 |
| test:x:continuation | 2 | 0 |
| test:x:opening | 1 | 0 |
| test:x:unchanged | 1400 | 0 |
| test:youtube_jason:opening | 1 | 0 |
| train:blog:continuation | 7745 | 7731 |
| train:blog:opening | 1478 | 1360 |
| train:blog:unchanged | 211 | 170 |
| train:linkedin:continuation | 151 | 0 |
| train:linkedin:opening | 131 | 0 |
| train:linkedin:unchanged | 431 | 0 |
| train:x:continuation | 119 | 0 |
| train:x:opening | 97 | 0 |
| train:x:unchanged | 10974 | 0 |
| train:youtube_jason:continuation | 35 | 0 |
| train:youtube_jason:opening | 5 | 0 |
| validation:blog:continuation | 469 | 466 |
| validation:blog:opening | 387 | 327 |
| validation:blog:unchanged | 208 | 172 |
| validation:linkedin:continuation | 2 | 0 |
| validation:linkedin:opening | 2 | 0 |
| validation:linkedin:unchanged | 117 | 0 |
| validation:x:continuation | 1 | 0 |
| validation:x:unchanged | 1399 | 0 |
| validation:youtube_jason:continuation | 2 | 0 |
| validation:youtube_jason:opening | 1 | 0 |

Quarantine reasons (identical exclusions in both arms):

- title_answer_prefix_requires_review: 347
- missing_continuation_context: 13
- paired_context_overflow: 3
- standalone_scope_requires_review: 1
- independent_topic_requires_review: 14994

## Prefix rates

| Arm | Split | Hits | N | Rate |
|---|---|---:|---:|---:|
| control | train | 326 | 9261 | 3.5201% |
| control | validation | 1 | 965 | 0.1036% |
| control | test | 0 | 961 | 0.0000% |
| independent | train | 0 | 9261 | 0.0000% |
| independent | validation | 0 | 965 | 0.0000% |
| independent | test | 0 | 961 | 0.0000% |

## Token distributions

Actual saved tokenizer; no model weights loaded. All admitted full chats fit 512. Three paired overflows were rejected, never truncated. Every admitted pair has identical supervised token IDs including EOT: delta zero. Installed Unsloth masking functions checked every candidate; actual HF collator padding checked.

| Arm:split:quantity | Min | Median | p95 | Max | Sum |
|---|---:|---:|---:|---:|---:|
| control:train:full_tokens | 78 | 375 | 487 | 512 | 3114146 |
| control:train:prompt_tokens | 53 | 98 | 136 | 209 | 925245 |
| control:train:supervised_tokens | 3 | 273 | 389 | 438 | 2188901 |
| independent:train:full_tokens | 73 | 369 | 483 | 512 | 3048725 |
| independent:train:prompt_tokens | 53 | 90 | 128 | 198 | 859824 |
| independent:train:supervised_tokens | 3 | 273 | 389 | 438 | 2188901 |
| control:validation:full_tokens | 92 | 422 | 487 | 512 | 360824 |
| control:validation:prompt_tokens | 49 | 78 | 114 | 164 | 78995 |
| control:validation:supervised_tokens | 8 | 344 | 404 | 438 | 281829 |
| independent:validation:full_tokens | 92 | 422 | 486 | 512 | 360237 |
| independent:validation:prompt_tokens | 49 | 78 | 110 | 164 | 78408 |
| independent:validation:supervised_tokens | 8 | 344 | 404 | 438 | 281829 |
| control:test:full_tokens | 81 | 425 | 490 | 512 | 365643 |
| control:test:prompt_tokens | 54 | 78 | 115 | 163 | 78560 |
| control:test:supervised_tokens | 5 | 346 | 401 | 433 | 287083 |
| independent:test:full_tokens | 81 | 425 | 489 | 512 | 365325 |
| independent:test:prompt_tokens | 54 | 78 | 113 | 163 | 78242 |
| independent:test:supervised_tokens | 5 | 346 | 401 | 433 | 287083 |

## Training-only examples

Parent 0, opening

Original: Write only the opening section, in the style of Jason Lemkin, of a blog post about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO.

Corrected: Write only the opening section, in the style of Jason Lemkin, of a blog post about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO.

Parent 1, continuation

Original: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO — 1. Your Support Queue Already Has the Expansion Signals. You Just Need Something Reading Them. Previous section ending: "Here are the 5 most actionable takeaways."

Corrected: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO. Previous section ending: "Here are the 5 most actionable takeaways."

Parent 2, continuation

Original: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO — 2. Bridge CRM Data Into Support (and Support Data Into Your CRM). Both Directions Matter. Previous section ending: "You’ll be surprised how much pipeline is hiding in plain sight."

Corrected: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO. Previous section ending: "You’ll be surprised how much pipeline is hiding in plain sight."

Parent 3, continuation

Original: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO — 3. Churn Signals Show Up in Support Conversations Long Before They Show Up in Usage Data. Previous section ending: "Even a simple flag that says “active opportunity” changes how support prioritizes."

Corrected: Continue this blog post in the style of Jason Lemkin about: 5 Ways to Turn Your Support Data Into a Customer Acquisition Channel with HappyFox’s Founder CEO. Previous section ending: "Even a simple flag that says “active opportunity” changes how support prioritizes."

## Dataset and split SHA-256

- control.jsonl: `8b0eb34fb9802b73513385c3246ccee676b299219bc206f5d6365fd36eb393a5`
- independent.jsonl: `c56804f1fdb9f1403ef8701482f5ab0a6f79a02ac155df166c6e26c63ef80e40`
- control_splits.jsonl: `df4879e2c8eed12bea48c0e125fcb01d7e29ab09901f0c2ad08df5a2c34d3778`
- independent_splits.jsonl: `25757369dfeaaef238ef629fdf7874d43a4868e2306e96ca4197b5bb57188ca6`

Full input/source/tokenizer identities are in raw/provenance.json. Split assignment records are identical; only dataset-specific meta hashes differ. Lineage records preserve parent row, group, source pointer, source-record hash and target hash. A strict subset of unchanged targets with unchanged ownership cannot introduce new near-duplicate cross-split pairs; source parents, groups and normalized-exact target overlap are checked directly.

## Controlled training plan and workload

No training is authorized or executed. config/training_plan.json preserves base family, rank16, alpha32, dropout0, seven target modules, adamw_8bit, LR1e-4, cosine schedule, warmup0.03, gradient clip0.3, two epochs, batch1/accumulation16, seed42, 512 context, no packing, and 400-step checkpoint/evaluation cadence. Base revision is unresolved: pin the same immutable revision before future training. No production trainer/config was changed.

9,261 training examples imply approximately 1,158 optimizer steps over two epochs, 43.3% of historical example exposure. Scaling the historical 3.37-hour run gives about 1.46 GPU-hours per arm; sequence mix and validation overhead make this an estimate rather than a guarantee.

## Recommended paired evaluation protocol

After separate authorization, train both matched arms fresh with identical configuration and seed. Existing full Relabel is descriptive, not a causal control. First compare fixed held-out blog tasks by explicit whole-post/opening/continuation type, then report full-post deployment transfer separately. Use designated development questions for tuning. Preserve the 30-topic gold benchmark and disclose its training-family exposure. Match prompts, generation seeds, temperature, token budgets and retrieval-off settings. Score completion/copying/format gates separately from calibrated style and writing. Retain every failure; pair by topic/task and bootstrap whole topics. Report all-cell outcomes, eligible-only outcomes, confidence intervals and missing cells. Repeat decisive training comparisons across seeds before validation claims. No evaluator changes are implemented here.

## Files and verification

New: host_finetune/instruction_pair.py; tests/test_instruction_pair.py; docs/data/INSTRUCTION_PAIR_V1.md; EXP-20261108-005-instruction-pair-v1. Updated: docs/project/state.json, tasks.json, HANDOFF.md. Existing construction/training/evaluation modules, source texts, datasets, experiments, gold and model artifacts are preserved. 123 focused tests passed. Manifest validation and project checker pass with the two known historical warnings. Final verification records hashes of delivered code and artifacts.
