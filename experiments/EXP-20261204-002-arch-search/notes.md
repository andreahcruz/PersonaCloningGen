# EXP-20261204-002 — overnight 3B architecture search

Exploratory only. Nothing here is an accepted architecture, and no adapter was installed. Full-scale 8B training was not started.

The comparison that can support architecture claims is the round-1 factorial: 96 Llama 3.2 3B BF16 LoRA adapters, 32 optimizer steps, five shared validation prompts. Later rounds are selected subsets and use different prompts. They are not pooled with round 1.

## What was completed

| Stage | What ran |
|---|---|
| Calibration | 6 base-model generations. All ended on `<|eot_id|>` (token 128009). |
| Round 1 train | All 96 adapters, 32 steps, effective batch 2. |
| Round 1 eval | 720 generations (144 medium-specific cells × 5 prompts). |
| Round 2 | 25 adapters continued to 128 cumulative steps and scored on 10 fresh prompts. |
| DPO | 6 of those 128-step adapters, 32 DPO steps, then 80 matched generations. |
| Not run | 256-step round, cross-context ablation, counterfactual fact swaps, second seed, contextual DPO, 8B training. |

## Generation budgets

Author-post lengths are in `metrics/length_distributions.json`. Train-split body tokens, Llama 3.2 tokenizer:

| Medium | n | p50 | p75 | p90 | max |
|---|---:|---:|---:|---:|---:|
| Blog | 1642 | 997 | 1667 | 2435 | 13431 |
| LinkedIn | 458 | 167 | 355 | 585 | 874 |
| X | 8741 | 35 | 47 | 68 | 998 |

The feasibility study's caps (blog 480, LinkedIn 256, X 80) were below what the base 3B model writes. With the end-of-turn token as the stop id, the base model finished all six calibration prompts: X at 71 and 77 tokens, LinkedIn at 229 and 282, blogs at 516 and 592. None hit the cap or a repeated 8-gram. Speed was about 36–39 tokens/second.

Caps used for the search, in `metrics/generation_config.json`:

| Medium | Max new tokens | Why |
|---|---:|---|
| X | 160 | Above the corpus 90th percentile (68). A tweet over 280 characters is still a format failure. |
| LinkedIn | 768 | Covers the corpus 99th percentile (749). |
| Blog | 1792 | Covers the corpus 75th percentile (1667). |

Preferred prompt budgets were met. The heaviest blog training prompt was 687 tokens. Round-1 blog eval prompts were 549–720 tokens.

## Round 1 completion

720 generations. 635 ended on the end-of-turn token, 76 hit the token cap, 9 were repetition.

| Medium | EOS | Token cap | Repetition | Over the platform character limit |
|---|---:|---:|---:|---:|
| Blog | 229/240 | 11 | 0 | no character limit in the scorer |
| LinkedIn | 234/240 | 4 | 2 | 3/240 over 3000 characters |
| X | 172/240 | 61 | 7 | 109/240 over 280 characters |

The cap problem from the feasibility study is mostly gone at 32 steps. The remaining X caps are the model writing a long post, not an authentic tweet being cut off: the corpus 90th percentile is 68 tokens, and the cap is 160. A finished X post can still fail the 280-character rule. That happened 109 times.

At 128 steps the cap problem came back for blogs. Of 130 blog generations, 37 ended on the end-of-turn token, 69 hit 1792, and 24 were repetition. One 128-step blog repeats a merchandise sentence until the cap (`raw/representative_round_samples.json`). More SFT on long blog targets taught the model to keep going.

## Architecture, from the 32-step factorial

Joint success is the existing gate: finished, inside the platform limit, on the topic (at least two content words), and not an 8-word copy of the system prompt. Style and perspective are distances to a profile of 300 training posts. Lower is closer. Evidence-word overlap is lexical uptake, not factual grounding. n is 5, and many blog cells tied at 5/5, so small rank gaps are not a decision.

Marginal effects are in `metrics/round1_effects.json`. A positive joint number means the first side of the contrast scored more joint successes out of 5. A negative style number means the first side was closer to the author profile.

**Blogs.** The cleanest cell was `blog__lightrag__p0s0f0`: 5/5 joint, no copies, style distance 2.99. Context-free format-only and dense-with-style-examples also scored 5/5. Across 24 matched pairs, turning the persona profile on cost 0.63 joint successes and made style worse by 0.40. Format instructions cost 0.38 joint successes and added 0.79 copy failures. Style examples slightly improved style distance (−0.11) and hurt joint success (−0.29). Dense retrieval improved style distance (−0.32) and perspective (−0.29) and added 0.19 joint successes, with 0.50 more copy failures. LightRAG added 0.63 joint successes against no retrieval and did not move style. LightRAG beat dense on joint success (+0.44) and lost on style distance (+0.32, farther).

**LinkedIn.** Retrieval hurt. Dense versus none was −0.69 joint successes and +0.94 copy failures. LightRAG versus none was −0.75 joint successes. Style examples helped joint success (+0.33) and barely changed style distance. The closest style was `linkedin__none__p0s0f1` at 0.713, with 4/5 joint successes. Several joint-trained context-free adapters scored 5/5.

**X.** LightRAG versus none was −1.0 joint successes and −1.19 platform passes. Dense was −0.56 joint successes. Profile injection helped joint success (+0.38). Style examples hurt it (−0.21) and hurt the platform limit (−0.38). The context-free control remains the right baseline. Style distances only span 0.68 to 1.00, so X style ranks are the least separated.

**Joint versus specialized.** Equal total examples (64) and equal steps (32). Joint training saw 22 blog, 22 LinkedIn, and 20 X examples. A specialist saw 64 examples of one medium. Mean joint successes, out of 5:

| Medium | Specialist mean | Joint-trained mean |
|---|---:|---:|
| Blog | 3.83 | 3.96 |
| LinkedIn | 2.96 | 3.21 |
| X | 1.88 | 2.58 |

Joint training was competitive on every medium and better on X in this panel. That is equal compute, not equal exposure to the target medium. It is not a reason to drop specialists.

**What consistently helped.** LightRAG on blogs, for finishing. Style examples on LinkedIn, for the joint gate. A persona profile on X, for the joint gate.

**What consistently hurt.** A persona profile on blogs. Detailed format instructions on blogs, mostly through copying. Dense or LightRAG on LinkedIn and X, through copying and, on X, through missing the character limit.

**Interactions.** Retrieval raises evidence-word overlap everywhere (about +17 to +23 words on blogs, +7 on X). That rise tracks whether evidence was in the prompt. It is not a grounding result. Format instructions and profiles raise copy failures when the system text gets longer. Style distance and joint success move in opposite directions often enough that a single score would hide the tradeoff.

Persona profiles and style examples are not redundant after 32 steps. They still move the metrics. On blogs they often move them the wrong way.

Whether those gains require context-aware training, rather than context only at inference, was not tested. No cross-context ablation was run.

## Training budget

| Steps | What happened |
|---|---|
| 32 | All 96. LoRA B norm about 7–8 after a zero reset, so the weights moved. LinkedIn loss fell (about 3.67 to 3.01 on the context-free run). Blog loss at the last step was higher than the first because the later posts are harder, not because every run diverged. Blogs still ended on the end-of-turn token. |
| 64 | Not a separate measured stage. |
| 128 | 25 selected adapters, fresh AdamW on the saved 32-step weights. Blog end-of-turn rate fell to 37/130. LinkedIn repetition rose to 52/130. Style distances did not improve on the new panel. |
| 256 | Not run. |

Architecture rank at 128 steps is not the same question as rank at 32 steps. Joint success at 128 steps mostly measures who hit the cap. The 32-step factorial is the one that can separate architectures. Extra SFT did not turn a weak cell into a strong one. It made the blog adapters worse at stopping.

The 128-step adapters are not a good starting point for a large DPO run until the stopping failure is understood. They have moved away from the base model, and they no longer finish typical blogs.

## Exploratory DPO

Existing preference data cannot support contextual DPO. `experiments/EXP-20261202-002-interleaved-sft/raw/preference_pairs.jsonl` has 740 context-free pairs (blog 320, X 200, LinkedIn 180, opening 40). The prompts are "write in the style of Jason Lemkin about …" with no retrieval, profile, or style block. Chosen and rejected were not written against this search's evidence. Attaching retrieval would have risked contradicting the chosen answer, so it was not done. Opening pairs were left out. The 32 training pairs were 11 blog, 11 LinkedIn, and 10 X, seed 29805. Their corruptions were overlong, unfinished, topic drift, repetitive, and two figure changes. The audit is `raw/dpo_pairs.json`.

Six 128-step adapters were updated for 32 steps. Beta 0.1, learning rate 5e-7, the locked recipe. The reference log probabilities were computed with that adapter loaded, before any DPO step. The 128-step files were not overwritten. New weights are `dpo_0032`. Max absolute change versus the blog LightRAG 128-step adapter was 1.5e-5.

Each candidate took about 22 seconds, including the reference pass. A 32-step blog SFT run took about 30–50 seconds. On these pairs, DPO was not more expensive than SFT. That would not hold for a corpus of full-length blog preference pairs.

Matched eval used the same 10 round-2 prompts. 53 of 80 outputs changed. 27 were identical under greedy decoding.

| Adapter | Medium | Style distance | Joint successes | End-of-turn |
|---|---|---|---|---|
| blog dense + style | blog | 2.61 → 3.03 (worse) | 3 → 1 | 6 → 2 |
| blog LightRAG | blog | 3.81 → 3.60 | 1 → 0 | 2 → 1 |
| joint context-free | blog | 2.91 → 3.22 | 4 → 2 | 4 → 5 |
| joint context-free | LinkedIn | 1.66 → 1.74 | 1 → 0 | 5 → 4 |
| joint context-free | X | 1.03 → 0.99 | 3 → 3 | 8 → 8 |
| LinkedIn format-only | LinkedIn | 1.83 → 1.52 | 1 → 1 | 2 → 2 |
| X dense | X | 0.93 → 0.93 | 5 → 5 | 10 → 10 |
| X context-free | X | 0.91 → 0.94 | 5 → 4 | 8 → 8 |

DPO did not improve style while making the posts more reliable. The one clearer style-distance drop (LinkedIn format-only) still had 6/10 repetitions. Blog joint success fell. X dense did not move. Rankings among these six did not change in a way that would pick a different 8B candidate. This does not say an eliminated SFT architecture would be worse after a real DPO run. The step count and learning rate were the locked recipe, not a search, and the preferences were context-free.

Context-aware DPO was not run. Whether context at DPO time adds anything beyond context at SFT time is unanswered.

## Runtime

Measured stage times, not counting the discarded attempt:

| Stage | Seconds |
|---|---:|
| Lengths, calibration, and data prep | about 700 |
| Round-1 training, 96 adapters | 2293 |
| Round-1 generation, 720 outputs | about 4340 |
| Round-2 continuation, 25 adapters, 96 steps | 1584 |
| Round-2 generation, 390 outputs | about 4890 |
| DPO training, 6 × 32 steps | 132 |
| DPO generation, 80 outputs | about 1060 |

Generation was the bottleneck, and it got worse after 128 steps because blogs ran to 1792 tokens. Training all 96 adapters took about 38 minutes once the batch fit in memory.

A first training attempt used physical batch 2. It started near 40 seconds per adapter, then the process grew to about 30 GB of committed memory and slowed to several minutes. Those weights were deleted and not scored. The recorded run is physical batch 1 with gradient accumulation 2, which is the same effective batch and stayed near 9.6 GB of GPU memory and about 30 seconds per blog adapter. Gradient checkpointing stayed on. Optimizer moments were not stored: 96 AdamW states do not fit in the free disk. Round 2 reloaded the weights and started a new AdamW.

LightRAG queries used `num_ctx` 4096 instead of the production 32768 so keyword extraction would not hold the GPU. The graph and the evidence budget were unchanged. 43 LightRAG queries were flagged as unsupported by the two-word overlap rule. They were still shown to the model. The working LightRAG store received keyword-cache writes. The snapshot was not edited.

## What an 8B confirmation should test

Keep the round-1 pattern, not the 128-step blog behavior, as the thing to confirm:

1. Blogs: LightRAG versus none versus dense, with profile and format off. The specialist `blog__lightrag__p0s0f0` and the context-free control.
2. LinkedIn: context-free, with and without style examples. Do not start from a retrieval-heavy prompt.
3. X: context-free control versus a persona profile, and one dense prompt as a negative control.
4. One joint adapter at the same total step count, scored on all three mediums.
5. Whether blog SFT past a short step count removes the end-of-turn stop. That showed up at 128 steps on 3B and should be checked before a long 8B run.

Do not treat 1B style ranks as evidence. Do not install any of these adapters. A larger DPO run needs preferences that match the prompt contract, a learning rate that actually moves the policy, and a check that the model still stops.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/lengths.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/calibrate.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/prepare_data.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/train_search.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/score_search.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/select_round2.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/prepare_round2.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/continue_round.py 96 step_0032 step_0128
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/generate_panel.py raw/eval_round2 step_0128 raw/generations_round2.jsonl raw/round2_ids.json
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-002-arch-search/config/dpo_explore.py 32 step_0128
```

Seed 29805. Same LoRA draw for every reset. Train-only Chroma collection `lemkin_train_only`. Persona profile hash `a9e9831e58218496bd1d195e1f360a0245c6a99fb4f5f15bb6e6a68086b3f513`. The gold file was not a scoring input.

## Limits

The round-1 panel has five prompts. Ties at 5/5 are common on blogs. There is no second seed. Evidence overlap is not grounding. The 128-step and DPO numbers use a different prompt panel and cannot be subtracted from the round-1 scores. DPO preferences do not match the contextual prompts. The reference policy was the loaded 128-step adapter, but a base-model log probability was not logged beside it. Round 3, the cross-context ablation, and the fact-swap checks were not run because generation after 128 steps had already used the time those studies needed, and another SFT extension would have repeated the blog runaway instead of answering a new question.
