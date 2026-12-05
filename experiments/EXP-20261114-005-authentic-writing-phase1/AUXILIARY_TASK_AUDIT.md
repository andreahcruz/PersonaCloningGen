# Auxiliary opening and continuation audit

Checkpoint 250 was trained from `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`. This audit reads that file, the admitted pool that produced it, and `derive()` in `experiments/EXP-20261111-007-multitask-preparation-repair/config/repair.py`. It does not claim that openings or continuations caused the completion behavior. No ablation in the repository has removed the whole auxiliary set and kept everything else fixed.

## How the tasks were built

For every admitted training blog, the builder looks for sentence-final spans. A cut is legal when the opening has at least 40 words and the following continuation, through the last sentence boundary, also has at least 40 words. Among legal cuts, a paragraph boundary is preferred, and the chosen cut is the one closest to character offset 1,200. The opening is `body[:cut]`. The continuation is the text from the next non-space character through the last sentence boundary. The two spans meet and do not overlap.

Of 1,642 admitted training blogs, 1,622 have such a pair and 20 do not. Those 20 stay eligible as complete articles. The failure is “no two adjacent 40-word sentence spans,” not an over-long document.

Instructions differ from the complete-article instruction:

- Opening: `Write only the opening section, in the style of Jason Lemkin, of a blog post about: {title}.`
- Continuation: `Continue this blog post in the style of Jason Lemkin about: {title}. Previous section ending: "{quote}"`, where the quote is the last sentence of the prefix, capped at 280 characters.

The assistant target is still author text. The opening target stops at the cut. The continuation target runs through the article’s last detected sentence.

## What checkpoint 250 actually saw

The execution file’s 4,000 training rows, supervised tokens summed from the file:

| Task | Visits | Share of visits | Supervised tokens | Share of tokens | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Complete article | 1,600 | 40.0% | 2,047,689 | 68.6% | 1,280 |
| Continuation | 600 | 15.0% | 603,320 | 20.2% | 1,006 |
| Opening | 800 | 20.0% | 226,859 | 7.6% | 284 |
| Complete X | 700 | 17.5% | 32,112 | 1.1% | 46 |
| Complete LinkedIn | 300 | 7.5% | 76,477 | 2.6% | 255 |
| Total | 4,000 | 100% | 2,986,457 | 100% |  |

The visit schedule is 32 article, 16 opening, 12 continuation, 14 X, and 6 LinkedIn slots per 80-row cycle. Under token-mean loss, the gradient share follows the token column, not the visit column. Complete articles supply more than two thirds of the supervised tokens. Continuations supply a fifth, because each continuation is a long suffix (mean 1,006 tokens), close to a full article. Openings are a fifth of the visits and 7.6 percent of the tokens. X posts are 17.5 percent of the visits and 1.1 percent of the tokens.

All 1,600 complete-article targets equal the parent document. All 800 opening spans and all 600 continuation spans are proper subsets. Opening targets have median 208 words. Their parent articles have a median of 997 body tokens.

## Repeated documents

The 4,000 training rows come from 2,630 source documents. Social posts appear once. Blog multiplicity:

| Tasks present | Documents |
|---|---:|
| Complete article only | 513 |
| Complete article and opening | 508 |
| Complete article and continuation | 305 |
| Complete article, opening, and continuation | 274 |
| Opening only | 9 |
| Continuation only | 12 |
| Opening and continuation, no complete row | 9 |

1,087 articles appear at least twice. 274 appear three times: once whole, once as the opening, once as the suffix. The opening and the continuation partition the article, so the repeated material is the same article shown as a whole and as two labeled pieces, not two overlapping fragments.

Thirty blogs appear only as an opening, a continuation, or both. Their complete texts are in the admitted pool and were not selected into the 1,600. Twelve other admitted training blogs appear in none of the five tasks. Unique blog coverage in the run is 1,630 documents out of 1,642 admitted training blogs.

Social coverage is the thin slice: 700 of 8,741 admitted training X posts (8.0 percent) and 300 of 458 admitted training LinkedIn posts (65.5 percent).

## What the end-of-turn token means

On a complete article, X post, or LinkedIn post, the final supervised token is `<|eot_id|>` after the full author text. That is an authentic document ending.

On a continuation, the target ends at the parent’s last sentence boundary and the instruction says to continue. The end-of-turn token is the authentic article ending, conditioned on a quoted prefix and a “continue” request. It is not an early stop.

On an opening, the instruction says “write only the opening section,” and the target stops near 1,200 characters. The end-of-turn token is the end of a requested partial. It is not the article’s ending. The model is taught that end-of-turn is correct after a few hundred tokens when the user asked for an opening.

## What removal would drop, and what it would not prove

Removing both auxiliary tasks would drop:

- Supervision that end-of-turn is correct at the end of a requested opening.
- Supervision that a quoted ending should be followed until the article’s real ending.
- 830,179 supervised tokens (27.8 percent of the training total), of which continuations are 603,320.
- 30 blog documents that are not already complete-article examples, unless those complete articles are added back.
- The ability to serve an explicit “write the opening” or “continue from this sentence” request. The intended application request is a complete post, so those two behaviors are outside the core interface.

It would not, by itself, show that the auxiliary tasks caused cap-stopped blogs. The observed failure on checkpoint 250 is the opposite of the opening label: at a 768-token blog budget the adapter’s early end-of-turn count was 0 of 30, and 20 of 30 hit the cap. Opening labels teach an earlier stop. Continuation labels teach a long suffix that ends at the real ending, which is also what the complete-article labels teach.

`EXP-20261114-002` is not this ablation. It replaced 49 openings, 33 continuations, 4 X posts, and 3 LinkedIn posts, mostly to move EchoSign and Adobe Sign material. Task counts stayed 1,600 / 800 / 600 / 700 / 300. Article completion was 2 of 6 versus 3 of 6 for checkpoint 250, and the opening-perspective distance moved away from the author. That run says those particular auxiliary visits are not required for the “So I had” opening. It does not say the auxiliary task family helps or hurts completion.

## Does any document need to be split?

No admitted blog, LinkedIn post, or X post exceeds 16,384 chat tokens. The longest blog is 13,494. Segmentation is not required for context. The October relabel file split blogs because its stored targets sit under about 445 output tokens, not because the articles exceed the current window.

## An isolation experiment worth running later

Do not train it in this phase. The interpretable comparison against checkpoint 250 changes one thing: the 1,400 auxiliary rows.

Hold fixed:

- Base model `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, rank-16 QLoRA, token-mean loss, 250 optimizer steps, batch construction of 16 examples, seed 42.
- The same 1,600 complete-article rows, the same 700 X rows, and the same 300 LinkedIn rows, including their current instructions and the original author targets.
- The October evaluator, the frozen suite, and checkpoint 250’s stored answers as the control.

Change:

- Drop the 800 openings and 600 continuations.
- Add the complete-article row for the 30 blogs that currently appear only as auxiliary tasks, so those documents are not silently deleted.
- Fill the remaining visits up to 4,000 from the same complete-article pool, in a seeded cycle, and write down the realized supervised-token total next to 2,986,457.

This does not match tokens. Replacing 1,400 auxiliary rows with complete articles at the observed article mean of 1,280 tokens would add roughly 0.96 million supervised tokens, because openings are short and the replacement articles are not. A token-matched filler mixes about 595 extra article visits, the 158 unused admitted training LinkedIn posts, and about 647 additional X posts, using the measured means (1,280, 248, and 46). That filler confounds auxiliary removal with more X coverage and more article repetition. It is a reasonable sensitivity run only after the visit-matched run, and only if the token delta is treated as a covariate rather than ignored.

Pre-register the read of the result before training:

- Primary: author style and perspective distance against checkpoint 250, same frozen judge and suite.
- Guardrails, not selection targets: task adherence, completion, copy failures, and writing quality where the existing judge is valid.
- A completion change on six articles is a small-sample observation. The 30-topic panel is the comparison that can move the recommendation.
- Do not also change social topics in this run. Topic wording is a second factor and belongs in its own comparison after the label pilot is accepted.

Unique coverage stays the current 1,630 blogs plus the same 1,000 social posts, unless the sensitivity filler adds social documents. Broader X coverage (8,741 available training posts versus 700 used) is a separate later change. One run should not drop auxiliary tasks, relabel topics, and expand coverage at the same time.
