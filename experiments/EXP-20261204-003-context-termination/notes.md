# Context ablation and SFT termination diagnosis

Exploratory only. This run does not install an adapter, does not resume DPO, and does not authorize 8B training.

DPO in `EXP-20261204-002` had already finished before this session. No process was interrupted. The six `dpo_0032` checkpoints, the preference file, and the 80 DPO generations are intact. `raw/dpo_status.json` records the commands and the resume path. No further DPO candidate was started. The GPU was idle at inspection.

## What was compared

Phase 1 uses the saved `step_0032` adapters only. Conditions are A (context-free train, context-free inference), B (context-free train, contextual inference), C (contextual train, context-free inference), and D (contextual train, matching inference). Each cell is the same five round-1 validation prompts. A and D are copied from `EXP-20261204-002/raw/generations.jsonl` when the adapter, prompt, evidence, greedy decoding, and token cap match. B and C were generated here. The final test set was not used.

Phase 2 re-scored the saved `step_0032` and `step_0128` checkpoints on those same round-1 prompts, audited the collated training labels, measured end-of-turn probability on five held-out blog posts, and trained two fresh diagnostic adapters.

Metrics are the overnight ones, reported separately. Joint success is a usability gate (complete ending, platform length, at least two topic words, copy span under 8, no refusal). It is not an authorship score. Style and perspective distances are surface proxies; real training posts sit near 0.7 and these blogs sit near 3. Evidence-word overlap counts shared content words. It is not factual grounding. The dense cache was built with the gold-body support filter, so overlap is inflated. Contextual prompts also give the copy metric more text to match. The generator's `repetition` label is dead when an end-of-turn token is present, so the tables also count an 8-word gram that appears at least three times.

Every difference below is five prompts. A one-prompt swing is inside the paired standard error. Those swings are trends, not decisions.

## Context-aware training

1. Context-free 32-step models can use injected context. On the blog specialist, dense or dense-plus-style evidence at inference moves finished posts from 2/5 to 5/5 and raises evidence-word hits from 0 to about 22, with copy failures staying at 0 or 1. The LightRAG prompt does the same kind of topical shift: the context-free model writes a generic "stuck in a rut" SaaS essay without the evidence and writes about the SaaStr Build lineup when the evidence is supplied. The joint context-free blog adapter is already 5/5 without evidence, so inference context has little joint-success room left. On the joint X adapter, dense evidence at inference moves joint success from 1/5 to 4/5. Paired standard errors on these joint-success deltas are about 0.2 to 0.4.

2. Context-aware SFT does not show a reliable extra benefit under the same inference prompt. Blog D minus B is +0.2, 0.0, and +0.4 joint-success points for dense, dense-plus-style, and LightRAG, with standard errors of 0.2 to 0.24. Style does not move closer in a consistent way: the dense D cell is farther (3.68 versus 3.33) and the LightRAG D cell is slightly closer (2.99 versus 3.18). The matched SaaStr Build texts from B and D are both on the event. The extra joint-success counts are mostly the completion assessor's ending check, not a visible writing-quality gap.

3. Context-aware SFT can hurt standalone generation in particular cells. The joint LinkedIn format adapter, evaluated without the format instruction, finishes 0/5. The same adapter with the format instruction finishes 5/5. The context-free joint adapter goes from 2/5 to 3/5 when that instruction is added. The interaction on joint success is +0.8 with a paired standard error of 0.2. Reading the endings shows why: several failures are hashtag lines, which the completion assessor rejects, while the format-trained prompt ends on a sentence. That is format compliance, and the style distance stays around 0.7 to 0.8. The X specialist trained with a persona profile and then shown that profile scores 1/5 with 3/5 token-cap hits, against 5/5 for the context-free X adapter given the same profile. The joint profile adapter does not show that cap failure.

4. Retrieval is the component that changes the draft when it is present at inference, and training on it is not required for that change on this panel. Style examples do not move style distance beyond the noise. Format instructions change whether LinkedIn ends as a punctuated post. The persona profile, on the X specialist, is the cell that looks harmful.

5. The mediums differ. Blogs pick up retrieved event details. LinkedIn joint success is mostly an ending-format gate. X joint success is mostly the 280-character gate, and shorter posts pass it more often even when the prose gets thinner.

6. Joint and specialist models differ at the baseline more than in the context interaction. The joint context-free blog adapter is 5/5 where the blog specialist context-free adapter is 2/5, on the same prompts and the same 32-step budget. Once inference context is added, both land near 4/5 or 5/5. The X profile harm shows up on the specialist and not on the joint adapter. This is one seed and five prompts.

7. Both the context-free joint adapter and the dense-trained joint adapter follow a planted fact. All 28 fact swaps mention the supplied value and not the alternate value. Changing ARR from $4 million to $40 million, growth from 15 percent to 65 percent, or the sales team from 3 to 30 changes the article, including the recommendation ("only three salespeople" versus "with 30 salespeople, is there room for more?"). The posts still invent generic benefits around those figures. The X versions add hashtags and run past a short-post shape. This is a synthetic-company check. It is not evidence about Jason Lemkin's historical beliefs. Context-aware training was not required for the fact to be used.

8. A full rebuild of context-conditioned SFT and DPO sets is not justified by this panel. Inference-time retrieval, style examples, and format instructions already move the 32-step context-free models. That is a hypothesis for the next small confirmation, not an architecture decision.

## Termination diagnosis

1. Two different failures were mixed together in the overnight 32-versus-128 comparison. On the blog dense-plus-style specialist, `step_0128` repeats itself until the cap: end-of-turn 1/5, text-level repetition 4/5, mean 1,535 tokens, joint success 0/5, against 5/5 end-of-turn and 585 tokens at `step_0032`. One output repeats the SaaStr Build opening paragraph. On LinkedIn, both the format specialist and the joint adapter collapse to short ungrammatical lines, including the shared fragment "Snowflake scaled rate ever have before It's growing." X gets shorter. Some of those short X lines are still on topic; some are not ("Wait, speaker roll saastreuropa will amazing June with" appears at both 32 and 128).

2. End-of-turn supervision was correct. All 6,144 saved training sequences end with token 128009, `<|eot_id|>`, which is this tokenizer's EOS id. The pad id is 128004, `<|finetune_right_pad_id|>`. After the trainer's label shift (logits `[:-1]` against labels `[1:]`), that end-of-turn id is inside the supervised labels on every sequence. Representative tails are complete sentences, such as "Let that be a challenge to all of us!" followed by the end-of-turn token.

3. No saved training target was truncated. The collate cap is 2,048. The longest sequence is 1,828 tokens (`blog__dense__p1s1f1`). Zero sequences lost their ending. One hundred percent of supervised tokens belong to complete responses.

4. Contextual prompts did not truncate targets. Blog target length is identical across retrieval settings (mean 746 tokens, max 1,143) because the same 64 posts are the labels. Context lengthens the prompt only. The heaviest prompt is 795 tokens. The corpus 90th percentile of 2,435 tokens never entered this run: `prepare_data.py` keeps blog posts in a 200–1,200 token band and drops any full chat sequence over 2,048 before training. A later run that lifts that band would be a new truncation regime.

5. On the context-free blog adapter, teacher-forced end-of-turn probability at the true ending of five validation posts falls from 0.91 on the base model to 0.82 at step 32 and 0.66 at step 128. Rank stays about 1. Probability in the middle of the post stays near zero. The model did not learn to stop mid-article, and it did not erase the stop token at a real ending. This probe does not cover the dense adapter that loops. The loops are a generation-trajectory failure: the sample repeats before it reaches an ending where the stop token would be likely.

6. An AdamW restart at 2e-5 contributes to the blog loop. It is not the cause of the joint social collapse. A fresh continuous run of `blog__dense__p0s1f0`, one optimizer, 2e-5, checkpoints at 0/32/64/128, emits end-of-turn on 5/5 at every checkpoint and stays near 520–590 tokens. Style distance at the continuous step 128 is 2.21, closer than 3.77 at its own step 32, with joint success 4/5. Restarting AdamW from the overnight step 32 at 2e-5 produces a 1,792-token repetition within 32 further steps (text-level repetition 4/5, one output begins "Source: Medium: blog."). The overnight continuation of that same checkpoint for 96 steps at 2e-5 is the severe cap failure. The first-batch loss after step 32 matches across these runs at 2.7186, so the step-32 weights are close. The same overnight step 32, restarted at 5e-6 for 96 steps, stays at end-of-turn 5/5 and about 600 tokens. It still trips the 8-gram detector on 3/5 through repeated stock phrases, and joint success falls from 5/5 to 3/5. Lowering the learning rate prevented the cap loop and did not fully preserve the step-32 drafts.

7. The deterioration is reproducible on the matched round-1 prompts for the adapters that failed overnight. It is not a side effect of the round-2 prompt panel. The failure mode is not one thing: blog dense-plus-style loops, LinkedIn emits fragments, X shortens. The context-free blog specialist is milder (end-of-turn 4/5, one cap, more text repetition, joint success 2/5 to 3/5).

8. For the blog specialist, continuous training through 128 steps kept stopping, and a 5e-6 restart avoided the cap loop. For the joint adapter, continuous training does not protect social length. Its blogs stay near 630 tokens and end-of-turn 5/5 through step 128. Its LinkedIn posts are still full length at step 64 (mean 289 tokens) and collapse by step 128 (mean 16 tokens), including the same Snowflake fragment as the overnight restarted checkpoint. Joint X is already shortening at step 64, including two token-cap hits, and is telegraphic at step 128. More steps, not the optimizer reset, are sufficient for that social collapse.

9. A 32-step SFT run with the current collate is safe to repeat. Continuing it with a new AdamW at 2e-5 is not safe. The labels and the end-of-turn mask are not the defect. For a later 8B run, keep one optimizer, stop a joint adapter by 32 steps unless a matched social-length check at 64 is clean, and do not restart at 2e-5. If a continuation is required, 5e-6 is the only restart that avoided the blog cap loop here, and it still needs a repetition read of the actual text. Do not append an end-of-turn token to a cut-off article; this training set did not need that, and it would teach a stop in the middle of a sentence.

## Recommendation before any DPO or 8B run

Use these as the minimum next checks, still exploratory:

- Keep the 32-step joint context-free adapter as the leading candidate, and put retrieval, style examples, and format instructions in the inference prompt.
- Confirm that recipe on 10–15 validation prompts. Five prompts cannot separate the LightRAG specialist trend from noise, and cannot clear the X profile cell.
- Do not train medium-specific context stacks until that confirmation says inference context is not enough.
- Do not build contextual DPO pairs yet. The finished DPO run used context-free pairs on 128-step adapters that do not stop or that emit fragments.
- Do not resume that DPO run.
- If any SFT is extended, use one optimizer. Checkpoint at 32 and 64. Read LinkedIn and X length before accepting a 128-step joint checkpoint. A blog specialist can be carried further with the same optimizer; a fresh AdamW at 2e-5 should not be used.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/audit_tokens.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/build_jobs.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/generate_ablation.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/score_ablation.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/train_diagnostic.py blog__dense__p0s1f0 --low-lr
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/continue_saved.py blog__dense__p0s1f0
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-003-context-termination/config/train_diagnostic.py joint__none__p0s0f0
```

`build_jobs.py` rewrites `raw/reused.jsonl`. `generate_ablation.py` appends. Re-running the trainers appends more diagnostic generations.

## Limits

One seed. Five prompts. No LLM judge. Style distance is not authorship. Dense evidence was gold-filtered when the cache was built. The completion gate treats a hashtag ending as unfinished, so some LinkedIn joint-success gaps are punctuation. The end-of-turn probe covers the context-free blog adapter only. The continuous runs are a second initialization; their step-32 loss matches the overnight run on the first resumed batch, and they are not bitwise copies of the overnight weights.
