# Recommended roadmap

Audit date: 2026-11-14. Revised the same day after review. Nothing here is authorized to run. Checkpoint 250 stays the comparison adapter.

The earlier proposal, 100 article steps and then four 40-step blocks, is withdrawn. Forty LinkedIn-only steps would need 640 rows, and the admitted train pool has 458. Alternative A was run as EXP-20261114-003 and did not replace checkpoint 250.

## Are we using the strongest evidence-supported method?

For the optimizer, yes. QLoRA with NF4 and LoRA on all linear layers is what Dettmers et al. found necessary to match 16-bit finetuning on their benchmarks, and rank was not the lever. Response-only cross-entropy is also how Llama 3 does supervised finetuning (their PDF page 16).

For the data schedule, no. The papers that actually train an author or a house style do not dump long documents and short instructions into one token-mean loss. StyleAdaptedLM trains style on a base model and then merges it into an instruction model, after finding that unstructured finetuning of the instruction model hurts instruction following. CharacterBot pretrains on the author's essays and then finetunes separate tasks. Llama 3 reports that short-only supervised finetuning regresses long-context skill, so the mix has to contain both lengths on purpose.

Our joint run is the condition those papers treat as the failure mode or as the naive schedule. The results match that warning. Checkpoint 250 writes long articles and is worse on task adherence. Three attempts to fix the mixture without changing the schedule failed: square-root weights, topic-free social prompts, and deleting EchoSign from the short visits only.

We should not adopt the rest of those papers. APR rewrites the author into the third person. CharLoRA's extra factors are a small gain on a different benchmark. DPO needs preferences this project decided not to collect. RAFT and ontology retrieval are different systems.

## Ranked training changes

### 1. Same 4,000 visits, article-first, then a one-step rotation

Expected benefit: high as a comparison, uncertain as a quality gain. This is the only proposed run that can say the schedule changed the result. It keeps every target, including the 600 sentence-final continuations.

Research support: StyleAdaptedLM, PDF pages 3 and 6; CharacterBot's document-then-task schedule, PDF pages 4–5; Llama 3's short-versus-long SFT result, PDF page 24. Those papers do not test this exact rotation.

Cost: the same 2,986,457 supervised tokens as checkpoint 250. The measured full pass at this token count took 4,207 seconds in EXP-20261113-001. Peak GPU on the article run was 15,623 MiB.

Complexity: medium. A new order and a checkpoint at step 80 whose scheduler state has to resume. No new loss code.

Risk: stage 1 can damage instruction following. Format-pure steps also give short tasks a larger share of Adam updates than their token share. Square-root weighting already moved opening perspective the wrong way by raising the short-task share inside mixed windows. The decision rule has to be allowed to keep checkpoint 250.

### 2. A larger unique-source run, only after that comparison

Expected benefit: medium, and confounded. The unused pools are real: 42 articles, 158 LinkedIn rows, and 8,041 X posts. Filling LinkedIn and adding 712 X posts increases supervised tokens by 150,722, about 5 percent, and steps by 57, about 23 percent.

Research support: QLoRA pages 8–10 say a suitable set can beat a larger mixture on a chatbot benchmark that is not ours. Our own topic-free run says changing the social wording does not fix topic adherence.

Cost: one longer session, on the order of 74 minutes if throughput stays near 712 supervised tokens per second. Same GPU peak class, because the longest article still dominates memory.

Complexity: medium. A new row set and a 307-step cosine horizon.

Risk: a win cannot be assigned to staging, coverage, or the extra steps. Social instructions remain the two generic placeholders. LinkedIn cannot grow past 458 rows without a repeat.

### 3. A long-document validation slice, then more steps only if it and the persona suite agree

Expected benefit: medium as a control, uncertain as more training. The token-mean validation loss moved from 2.7068 at step 200 to 2.7042 at step 250. That plateau is on 16 short or medium rows. It cannot say whether article endings are still being learned.

Research support: this is our measurement, not a paper. Llama 3's mixture result says more short-only steps would be the wrong extra budget.

Cost: low to score a frozen validation slice during the run. Another 100–200 steps only if the gate opens.

Complexity: low.

Risk: a second pass over the same articles increases exposure to the 82 EchoSign articles and the 274 blogs that are already seen three times. The persona suite has to be allowed to reject the longer run.

## What is speculative

- The follow-up named in the square-root report: square-root weights on articles and continuations only, with openings left on token-mean. That is a real, narrower hypothesis, and it is still one mixed run. It does not give short posts their own steps, and the full-plan square-root run already traded article length for a worse opening. Rank it below the staged schedule. Do not make it the next run unless the staged run is refused.
- Training a style LoRA on the non-instruct base and merging the delta into the instruct weights, as StyleAdaptedLM does. The paper supports it against their empty-instruction baseline. We do not have a measured merge from the base checkpoint we would need, and our paired chat SFT is not their baseline. Use this only if stage 1 on the instruct model fails the instruction check and stage 2 cannot repair it.
- CharLoRA. Supported on Lu Xun multiple-choice, generative QA, and sentence transfer. Not supported for English social posts or for our evaluator.
- APR. The ablation prose reports a style-score drop without it. The method's own example is a third-person summary. For a first-person writer that is a likely harm.
- DPO. Supported when human or reward-model preferences exist. They do not exist here for voice.
- Holding out the 82 EchoSign articles. This is the causal control named in EXP-20261114-002. It answers whether those articles are sufficient for the "So I had" opening. It does not train a better author model, and it removes authentic documents. Run it only as a paired negative control, not as the candidate.
- RAFT, style retrieval, and a larger LightRAG index. Real methods, wrong question for this training decision.

## What the withdrawn schedule got wrong

Counts below are from `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl` (4,000 train rows) and the admitted pool in EXP-20261111-007. Batch size is 1 and accumulation is 16, so one optimizer step is 16 visits.

1. Four consecutive 40-step blocks put the last 40 updates on one format. With cosine decay, those updates are also the smallest learning rates. A one-step rotation removes that recency block. It does not remove the decision to train articles first, while the learning rate is still high.
2. LinkedIn-only 40 steps need 640 visits. The admitted train pool has 458 LinkedIn rows and 424 families. The execution file uses 300 rows and 281 families. The unused remainder is 158 rows. No schedule below repeats a row.
3. Continuations are the sentence-final finishing task. `repair.py` cuts an opening and a continuation on sentence boundaries, and the continuation target runs from that cut through the last sentence end. October's gain came from putting `<|eot_id|>` on a finished span. Dropping the 600 continuation rows leaves the 800 openings, whose end-of-turn is an interior sentence, as the only partial-document signal. That teaches a stop before the conclusion. Both schedules below keep all 600 continuation rows and their targets.
4. The withdrawn stage 2 added 640 article visits on top of 1,600. Only 42 eligible articles are unused (48,679 supervised tokens). Those 640 visits would have been repeats. Alternative A uses each of the 1,600 articles once: 1,280 in stage 1 and 320 deferred into stage 2. Overlap of those two sets is zero. Unique article coverage stays 1,600 of 1,642.
5. A is the controlled comparison: same rows, same targets, same 250-step cosine. B adds sources and changes the horizon. A format-pure step still changes one thing inside A. The loss remains the mean over the supervised tokens in the 16-example window, and that mean is not divided again by the accumulation count. A window of 16 articles averages about 20,600 tokens. A window of 16 X posts averages about 730. Each window is one Adam update. Articles are 68.6 percent of tokens and, under A, 100 of 250 updates. X is 1.08 percent of tokens and 43 of 250 updates, plus 12 X visits inside two remainder windows. This is a step-share shift. Square-root loss already tested a smaller short-task reweight and lost on opening perspective. A is therefore schedule plus step-share, on an unchanged row set. It is not a pure shuffle of the original mixed windows.
6. Every admitted X instruction is `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`. Every admitted LinkedIn instruction is `Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway`. Blogs have titles. Staging does not add a topic. EXP-20261113-002 already removed the placeholder and did not fix the generic LinkedIn opening or opening task adherence. Neither alternative claims a social topic-adherence result.

## Alternative A, the controlled comparison

Not launched in the first audit. It was then run as EXP-20261114-003. The result did not replace checkpoint 250. The schedule below is the record of what was authorized, not a second run.

### Schedule

Fresh rank-16 QLoRA. Do not load checkpoint 250 or the October adapter. Same 4,000 execution rows, consumed in their current file order within each task. No new sample.

- Stage 1, steps 1–80: the first 1,280 complete-article rows in the execution file. 1,280 documents, 1,651,328 supervised tokens. Mean length 1,290 supervised tokens. The deferred 320 articles are slightly shorter on average, 1,239, because file order is not a length sort.
- Stage 2, steps 81–250: 170 steps, 2,720 visits. Quotas are 320 articles, 800 openings, 600 continuations, 700 X posts, and 300 LinkedIn posts.

Pure steps, 168 of them: 20 article, 50 opening, 37 continuation, 43 X, 18 LinkedIn. Build them by always taking the task with the largest remaining divided by its quota, and breaking ties toward the larger remainder. That rule produces a maximum consecutive run of one. The first sixteen steps are opening, X, continuation, article, LinkedIn, opening, X, continuation, opening, X, article, continuation, LinkedIn, opening, X, opening. The last eight are LinkedIn, continuation, article, X, opening, continuation, X, opening.

The other two steps are mixed, because 600, 700, and 300 are not multiples of 16. Insert them after pure steps 56 and 112, so they are not the end of training.

- After pure step 56: 8 continuations, 4 X, 4 LinkedIn.
- After pure step 112: 8 X, 8 LinkedIn.

The longest pure-format run is one step. LinkedIn's 18 pure steps are spread through the stage. They are not 40 steps at the end. The 320 deferred articles are the article visits in this rotation. They are not a second pass.

### Counts

| Task | Visits | Distinct documents | Families in the execution rows | Supervised tokens | Eligible pool left unused |
|---|---:|---:|---:|---:|---:|
| Complete article | 1,600 | 1,600 | 1,537 | 2,047,689 | 42 documents, 48,679 tokens |
| Opening | 800 | 800 | 783 | 226,859 | 822 |
| Continuation | 600 | 600 | 593 | 603,320 | 1,020 |
| X | 700 | 700 | 689 | 32,112 | 8,041 |
| LinkedIn | 300 | 300 | 281 | 76,477 | 158 |

Total supervised tokens stay 2,986,457. Unique documents in the plan stay 2,630. The same 274 blogs are still seen as article, opening, and continuation. Twenty-one continuation documents are not in the 1,600 articles. That is the existing plan, not a new overlap.

### Loss, optimizer, and learning rate

Assistant-only token mean inside the current window, the same check as segment-006 `worker.py` lines 205–209. AdamW 8-bit, learning rate 1e-4, cosine, warmup ratio 0.03. On a 250-step horizon the trainer's warmup is 8 steps. Max gradient norm 0.3. Weight decay is unset in the SFT config, so it stays the library default of 0. One scheduler for all 250 steps. Do not rebuild it at step 80. A checkpoint there has to restore `scheduler.pt`.

Under that cosine, the learning rate is 1e-4 at step 8, about 8.0e-5 at step 80, about 2.5e-5 at step 170, and 0 at step 250. Stage 1 therefore sees the high learning rates. Stage 2 sees the decay, but it starts near 8e-5, not at the floor. Short posts are not trained only at the bottom of the schedule, because their steps are spread through the decay.

### Cost

Same token count as the run measured at 4,207 seconds and about 712 supervised tokens per second. Budget one hour plus checkpoint time. GPU peak on the long-article run was 15,623 MiB of 16,303, with 680 MiB headroom. Host available RAM fell to 386 MB during segment-006. Keep the existing RAM, GPU, and disk floors. Batch 1 means the long windows do not stack sixteen articles in memory at once.

### What a win would mean

The row set is unchanged, so a difference from checkpoint 250 is order and the step-share shift above. It is not evidence that more of the author's posts were learned, and it is not evidence that social topic labels work. The social strings are the same placeholders.

### Decision

Same frozen 24-prompt suite, retrieval off, October metrics, mean and median, X and LinkedIn counted as one prompt each. Writing stays unscored unless the existing injection check passes. Diagnostics, not a new score: "So I had", EchoSign or Adobe Sign, early end-of-text, length-cap stops, article words.

Replace checkpoint 250 only if task adherence improves by an interval that excludes zero, style and perspective do not worsen by an interval that excludes zero, article length does not fall back to the relabel adapter, and copy failures stay at zero. Do not deploy stage 1 alone. A generic LinkedIn opening that still says "So I had" is a recorded diagnostic, not a reason to delete articles and not a topic-adherence failure of the schedule. The prompt is generic in the training data too.

## Alternative B, the confounded expansion

Not launched, and not the next session. Use it only if A has been scored and the project then chooses a quality run over a cleaner comparison.

### Schedule

Same fresh initialization, same loss, same AdamW 8-bit settings. Horizon 307 steps, so the 0.03 warmup ratio resolves to a new integer. The 250-step trainer used 8, which is the ceiling of 7.5. The same ceiling at 307 is 10. Log the integer the trainer actually reports and do not reset the scheduler.

- Stage 1, steps 1–80: the same first 1,280 execution-file articles. 1,651,328 supervised tokens.
- Stage 2, steps 81–307: 227 steps, 3,632 visits.

Stage 2 contents, each document once:

- 362 articles: the deferred 320 from the execution file (396,361 tokens) plus all 42 unused articles (48,679 tokens).
- 800 openings and 600 continuations, unchanged.
- 458 LinkedIn rows: the original 300 (76,477 tokens) plus the 158 unused (37,246 tokens).
- 1,412 X posts: the original 700 (32,112 tokens) plus the first 712 unused X rows in `admitted_task_pool.jsonl` (64,797 tokens).

Pure steps: 22 article, 50 opening, 37 continuation, 28 LinkedIn, 88 X. The same largest-remainder rule has a maximum run of two, because X is 88 of 225 pure steps. The last pure step is X. Two mixed windows hold the remainders: 10 articles, 8 continuations, 10 LinkedIn, and 4 X. Place them after pure steps 75 and 150.

### Counts and exposure

Supervised tokens: 3,137,179. That is 150,722 more than checkpoint 250, 5.0 percent. Optimizer steps: 307 instead of 250, 22.8 percent more. The extra steps are mostly short posts, so updates grow faster than tokens.

Unique articles become 1,642 of 1,642, across 1,577 families in the pool. Unique LinkedIn rows become 458 of 458, across 424 families. Twenty-nine of those families contain more than one admitted row, 63 rows in total. Those rows are different posts in a shared family, not a second visit of one row. Unique X documents become 1,412. Sixteen of the 712 added posts share a family with an X post already in the execution file. The other 7,329 eligible X posts stay unused.

### Cost

About 5 percent more tokens than a run measured at 4,207 seconds. At the same 712 tokens per second that is about 74 minutes, plus the same checkpoint and RAM risk. The longest sequence is still an existing article, so the GPU peak stays in the 15.6 GiB class rather than growing with the step count.

### What a win would not mean

B changes the row set, the article coverage, the LinkedIn coverage, the X sample, the step horizon, the warmup length, and the learning-rate path. A better 24-prompt score cannot be credited to staging. The social instructions are still the two placeholders, so a social topic result is still not a topic-label result.

## Which one to run

Run A if the next GPU session is allowed. It is the comparison that can still be explained, it keeps the continuation targets that match the October label repair, and it stays inside the pools. Then freeze the winner and do the missing panel: prompt-only, the frozen adapter on the 30-topic file with retrieval off, and one hybrid with the existing train-only index.

Do not run B in that session. The extra authentic text is real, and it is the wrong instrument for the schedule question. Five percent more tokens and a full LinkedIn pool will still be available after the panel. They do not repair the generic social instructions.

If no training is approved, freeze checkpoint 250 and spend the effort on that panel. Another joint token-mean variant is not the substitute.

## Project sequence, after or instead of that run

Do these in order. Do not start ontology extraction or a RAFT run while the standalone candidate is still moving.

1. Freeze the standalone candidate. That is checkpoint 250 if the experiment above is not approved or does not win. It is the new adapter only if the decision rule fires.
2. Add the missing prompt-only arm: same base, structured persona prompt, retrieval off, 30-topic gold file, October rubric. Describe the existing "PersonaRAG" row as dense retrieval without an adapter.
3. Score the frozen standalone candidate on that same 30-topic file, retrieval off. State the TASK-002 exposure limit. Do not regenerate the gold file.
4. One hybrid row: the frozen standalone candidate plus the existing train-only index, retrieval on, same file. This is the M5-shaped comparison we can actually run. It is not an ontology.
5. Keep F-REL in the table as the October adapter plus a partial graph, with 2,713 of 13,140 documents and the 52/120 quantity caveat. Do not rebuild that snapshot to chase a claim.
6. Ontology only if the report will claim one. The minimum is human admission of the five pending blogs, real assertions, and a retriever that calls `retrievable_assertions`. Until then the report says ontology retrieval is not implemented.
7. Point `backend/main.py` at the one system the report is willing to demo, and name it on the screen. The current path is `generate.py` against `lemkin_content`.

RAFT, CharLoRA, DPO, and a full LightRAG reindex are optional extensions. They are not required to compare base, prompting, dense retrieval, standalone finetuning, and the existing graph hybrid. They are required only if the report claims those extensions.
