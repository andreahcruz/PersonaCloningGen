# Research roadmap

Six steps. Stop when a step's rejection rule fires. Do not start these from this document. Do not spend `EXP-20261118-001`'s unused test file before step 6.

## Step 1 — Rescore saved drafts

1. **Hypothesis.** Adapters that tied on October style already differ on unsupported links and stock openings.
2. **Why.** `EXP-20261118-002` moved citation rate while style intervals included zero. Stock openings were hand-counted on six prompts (`EXP-20261114-002`).
3. **Control.** Checkpoint 250's saved text. No new decoding.
4. **Intervention.** A frozen scorer only.
5. **Data.** Existing JSONL for checkpoint 250, seed 43, step 215, step 429, and the raw-text arm. No new corpus.
6. **Contract.** Definitions of numeric literals, URLs, handles, and the "So I had" / EchoSign list written before the counts are read out as a decision. October code unchanged.
7. **Seeds.** None.
8. **Cost.** CPU. No new adapter files.
9. **Outcomes.** Rates by adapter and format. Guardrail: do not promote.
10. **Stop.** If the rates do not separate any adapter from checkpoint 250 on the 32-prompt blog set, invention is not an automatic signal. The training step then needs a human panel of 24 drafts before it can claim factual restraint.
11. **Establishes.** Whether the metric hid a difference, or the tie is real on these failures too.

## Step 2 — Adapter × dense-retrieval pilot

1. **Hypothesis.** An adapter that loses retrieval-off can beat checkpoint 250 when both see the same filtered evidence.
2. **Why.** Dense retrieval helps the base and hurts checkpoint 250 (`EXP-20261114-004`). Seed 43 and step 215 have never been crossed with the index.
3. **Control.** Checkpoint 250, both pipelines.
4. **Intervention.** The adapter identity. Evidence and prompts are shared.
5. **Ownership.** Prompts whose families are outside the 4,000-visit file, the step-215 train file, and the all-blog train file. All-blog weights are excluded.
6. **Contract.** `ADAPTER_PIPELINE_INTERACTION_PLAN.md`. 12 prompts. Budgets 800/320/120. Retrieval log required. Gold article excluded.
7. **Seeds.** One decoding seed rule. No training seed.
8. **Cost.** On the order of a few GPU-hours of generation. No new checkpoints. Store raw generations, about the size of one 120-cell panel, not a model shard.
9. **Primary.** Sign of the style gap versus checkpoint 250, by pipeline. Guardrails: copied retrieval spans, unsupported links, stock openings.
10. **Promote** nothing. **Reject** the reversal claim if no gap changes sign by a margin whose interval excludes zero at the pilot's large-effect scale. **Stop** rather than adding LightRAG, style exemplars, and decode tweaks in the same pass.
11. **Establishes.** Whether pipeline choice can reorder these four systems. It does not establish a new training method.

## Step 3 — Style exemplars, only if step 2 shows factual context hurts every finetuned adapter

1. **Hypothesis.** A single same-medium exemplar moves style without the claim-support machinery, and k=1 is enough (RAGs to Style found k=3 worse than k=1 on LaMP).
2. **Why.** Factual RAG and style are different mechanisms. We have only tested the factual one.
3. **Control.** Retrieval-off finalists from step 2.
4. **Intervention.** One exemplar block.
5. **Data.** Train-only, family-disjoint, not the prompt's article.
6. **Contract.** Same 12 prompts.
7. **Seeds.** Decoding only.
8. **Cost.** About an hour of generation for two finalists.
9. **Primary.** Style and stock-opening rate. Guardrail: 12-word copy from the exemplar fails the arm.
10. **Reject** if style moves away by as much as dense retrieval did (+0.13 on the old panel is the reference harm). Do not proceed to RAFT in that case until the prompt template is redesigned.
11. **Establishes.** Whether style retrieval is a separate, useful channel on this author.

## Step 4 — One conditioning continuation

Run only after step 1 says the scorer separates drafts, or a 24-draft human screen replaces it. Skip if step 2 finds a pipeline reversal that already meets the product goal without new weights.

1. **Hypothesis.** Masking person-name tokens in the loss, while keeping the authentic article, reduces stock openings and unsupported names more than extra title-only steps do.
2. **Why.** Liu et al. measured name copying and a masking reduction on other authors. Our auxiliary deletion did not remove the opening; the articles remain (`EXP-20261114-002`).
3. **Control.** Arm A, title-only continuation, same documents and step budget.
4. **Intervention.** Arm B masks person-name tokens in the labels. Nothing else.
5. **Data.** The 1,829 train-only blogs from `EXP-20261118-001`. Complete articles only. Validation families stay out.
6. **Contract.** Development: the existing 32 prompts. Scorer from step 1. October style is a non-inferiority guardrail.
7. **Seeds.** One training seed. A second seed only if arm B passes the gate.
8. **Cost.** 60 steps, learning rate 1e-5, from checkpoint 250, per arm. A few GPU-hours if host RAM holds, plus generation. Storage: two small adapters and optimizer states, with the same three-checkpoint cap as segment-006.
9. **Primary.** Stock-opening rate and unsupported-name rate. Guardrails: October style, copy gate, citation rate.
10. **Reject** if arm B is not better than arm A on the primary rates, or style regresses past the 0.05 margin with an interval above the non-inferiority line. **Do not** open the test file.
11. **Establishes.** Whether name supervision, rather than more steps, carries the autobiographical prior. It does not establish extractive briefs. That remains a later single-intervention cell if masking fails and step 1 showed invention of numbers rather than names.

## Step 5 — EchoSign article holdout, only if step 4 fails

1. **Hypothesis.** The 82 complete articles that mention EchoSign or Adobe Sign are sufficient for the stock opening.
2. **Why.** The complement was specified in `EXP-20261114-002` and not run. Step 4 is the version that keeps the prose. This is the version that deletes the cluster.
3. **Control.** A matched continuation that keeps those articles.
4. **Intervention.** Replace those complete-article visits with other eligible train blogs, length-matched as closely as the pool allows.
5. **Data.** Train families only.
6. **Contract.** Same 32 prompts plus the generic LinkedIn line reported as one cluster, not six topics.
7. **Seeds.** One, unless it passes.
8. **Cost.** Same 60-step class.
9. **Primary.** Stock-opening rate.
10. **Reject** if the rate does not fall. Do not follow with a general proper-noun purge.
11. **Establishes.** Whether that cluster is causal.

## Step 6 — Confirmation, once

1. **Hypothesis.** The survivor from steps 2–5 beats checkpoint 250 on the pre-registered primary endpoint out of sample.
2. **Why.** Development prompts have been reused.
3. **Control.** Checkpoint 250, same prompts, same pipeline as the survivor.
4. **Intervention.** Whatever single change survived.
5. **Data.** The unused 16 Dear SaaStr and 16 conventional titles. No social addition.
6. **Contract.** Frozen before this generation. One look.
7. **Seeds.** The seed pair if the claim is about training; otherwise the one surviving adapter.
8. **Cost.** About three GPU-hours of generation at the historical 32-draft rate, less if the budget stays at 800 tokens.
9. **Primary.** The endpoint that passed the gate, plus style non-inferiority, copy, and citation rate.
10. **Promote** only if the confirmation interval agrees. Otherwise checkpoint 250 remains the deployed blog adapter and the result is a development-only effect.
11. **Establishes.** A holdout confirmation, not optimality over untested methods.

## Explicitly not on this roadmap

Another seed of the 4,000-visit file. A fourth title-only epoch. Qwen rewrites. A rank sweep. CharLoRA. APR third-person paraphrases. Rebuilding the LightRAG snapshot. A social adapter before a topic audit with human-cleared labels. Bayesian search over learning rate and mixture.
