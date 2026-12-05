# Production generation ceilings

Historical evaluation budgets stay where they are. The October panel and `EXP-20261114-004` used 768 new tokens for blogs and talks, 320 for LinkedIn, and 160 for X, inside a 2,048-token context. This note does not change those budgets or any stored generation.

A ceiling is the number of new tokens the decoder is allowed to emit, including the end-of-turn token if the model produces one. It is not the length the model should aim for. Expected length below is the authentic-document interquartile range. The ceiling is the smallest measured authentic quantile that lets the stated share of source documents finish, plus one token for `<|eot_id|>`.

Tokenizer and percentile rule are the same as `CORPUS_LENGTH_ANALYSIS.md`. “Accommodated” means the authentic body token count is less than or equal to `max_new_tokens - 1`, so a faithful copy of that document can still emit end-of-turn inside the ceiling.

## Expected length

Eligible cleaned documents, one row per source line:

| Format | Typical words (P25–P75) | Typical body tokens (P25–P75) | Median words | Median body tokens |
|---|---:|---:|---:|---:|
| Blog | 325–865 | 450–1,196 | 526 | 718 |
| LinkedIn | 69–219 | 95–292 | 118 | 161 |
| X | 17–34 | 29–58 | 22 | 40 |

Checkpoint 250’s 1,600 training articles are longer than this corpus: median 725 words and about 1,000 supervised tokens. A model that imitates the training slice will land above the corpus median even when it is not padding.

## Recommended ceilings

| Format | Default `max_new_tokens` | Authentic documents accommodated | Extended `max_new_tokens` | Authentic documents accommodated |
|---|---:|---:|---:|---:|
| Blog | 2,008 | 90.0% (body P90 is 2,007) | 2,646 | 95.0% (body P95 is 2,645) |
| LinkedIn | 551 | 90.2% (body P90 is 550) | 675 | 95.2% (body P95 is 674) |
| X | 91 | 95.1% (body P95 is 90) | 220 | 99.0% (body P99 is 219) |

The default blog and LinkedIn ceilings are the P90 body length plus the end-of-turn token. The X default is P95 plus end-of-turn, because the X P90 (76, including end-of-turn) sits close to a long tail: P95 is 90 body tokens and P99 is 219. Using P90 as the X ceiling would cut posts that are still ordinary members of the top decile.

P99 blog length is 4,135 body tokens, so the extended ceiling that covers 99.0 percent is 4,136. The longest blog needs 13,432 new tokens to finish. That maximum is an outlier (10,557 words), not a default. Use it only when a request is specifically for a piece of that scale.

These numbers are the measured quantiles plus one. They are not rounded to 2,048 or 512.

The frozen ceilings accommodate much less of the blog distribution and almost all of the X distribution:

| Frozen budget | Blog body lengths covered | LinkedIn | X |
|---|---:|---:|---:|
| 768 / 320 / 160 | 53.3% | 77.4% | 98.5% |
| 1,700 (blog only, small suite) | 85.9% | — | — |
| 2,800 (blog only, two prompts) | 95.7% | — | — |

## What the stored generations show

Stored `stop_reason`, `generated_tokens_including_stop`, and word counts were read and not rewritten. Natural end-of-turn means `stop_reason == eos`. Token-cap means `stop_reason == length`. Stored `early_eos` means an end-of-turn before half the budget. Latency is the mean of the stored per-cell seconds.

### Checkpoint 250, retrieval off, 30-topic panel (`EXP-20261114-004`, arm B)

| Format | Budget | Cells | Mean generated tokens | Median words | End-of-turn | Hit the cap | Early end-of-turn | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Blog | 768 | 30 | 693 | 572 | 10/30 (0.333) | 20/30 (0.667) | 0/30 | 24.9 |
| LinkedIn | 320 | 30 | 305 | 248 | 4/30 (0.133) | 26/30 (0.867) | 2/30 | 10.9 |
| X | 160 | 30 | 140 | 116 | 8/30 (0.267) | 22/30 (0.733) | 4/30 | 5.1 |
| Talk | 768 | 30 | 696 | 584 | 7/30 (0.233) | 23/30 (0.767) | 2/30 | 24.9 |

Blog words on this panel (median 572, mean 529) match the authentic word median of 526. That match is partly mechanical: 20 of 30 blogs were cut off, so the word counts are shorter than the unconstrained drafts. The budget covers only 53 percent of authentic blog body lengths and sits below the training-article median. The blog cap rate is an artificially low ceiling relative to both the corpus upper half and the training distribution. It is not evidence that a finished checkpoint-250 article wants to be 529 words.

LinkedIn is both. The 320 budget misses 22.6 percent of authentic posts, so some cap hits are documents the author actually writes longer than the budget. The median draft is 248 words, above the authentic P75 of 219, and the cap rate is 0.867, well above the 0.226 share of posts that need more than 320 tokens. Most LinkedIn cap hits are the model writing past a typical post. The budget is also too low for the authentic P90 (550 body tokens).

X is model verbosity. The 160 budget covers 98.5 percent of authentic posts. A typical authentic post is 22 words and 40 body tokens. The panel median is 116 words, about four times the authentic median, and 22 of 30 cells hit 160. Raising the X ceiling toward the model’s current drafts would preserve a length the source posts do not have.

The same adapter with dense retrieval (arm C) still hits the blog cap on 12 of 30 cells and the X cap on 17 of 30. Retrieval does not remove the length behavior. The structured prompt on the base model (arm A) hits the blog cap on 9 of 30 and the X cap on all 30. The X cap on the base model says the 160-token thread-length habit is not only an adapter effect. The blog difference is the adapter: checkpoint 250 hits the blog cap twice as often as the structured base prompt, at a similar word count only because both are being cut.

### Checkpoint 250 on the six-prompt suite, longer blog budget

`EXP-20261112-001` gives the multi-task adapter 1,700 new tokens on six blog articles. Mean generated tokens 1,589, median words 1,280, end-of-turn on 3 of 6, cap on 3 of 6. Median words 1,280 sit between the authentic P75 (865) and P90 (1,446), and above the training-article median (725). With room, the adapter writes a long article, not the corpus median. Three of six still hit 1,700, so 1,700 is not yet a finished-article ceiling for this adapter.

`EXP-20261112-002` variant 2 raises two of those articles from 1,700 to 2,800 and leaves the prompt alone. Both ended on end-of-turn. One grew from a capped 1,362 words to 1,637 words. The other stayed 1,064 words. The larger budget finished the clipped article and did not pull either article back to the authentic median. A leading length sentence in variant 1, still at 1,700, moved one article from 1,362 words to 1,111 and the other from 1,064 to 678. End-of-turn appeared, and the requested 600–1,100 word band was not a reliable outcome. That is the evidence against putting a word target in the training prompt.

The October relabel adapter, on the same six articles at 1,700 tokens, ended every cell by end-of-turn at a mean of 404 tokens and 323 words. That is the length of the October training pieces, which never exceeded 445 blog output tokens. It completes inside 768 because it writes short pieces, not because 768 fits the author’s articles.

Later 250-step adapters (square-root loss, topic-free social instructions, auxiliary ablation, staged schedule) show the same pattern at 1,700 blog tokens: cap rates from 1/6 to 5/6, and median drafts still far above the authentic median. None of those runs is a reason to change the checkpoint-250 ceiling recommendation.

### Pace and memory

On the 30-topic panel, checkpoint 250 produced about 28 blog tokens per second (693 tokens in 24.9 seconds), the same pace on LinkedIn and X. At that measured pace, and only as a planning figure:

| Ceiling | New tokens | Approximate generation time |
|---|---:|---:|
| Blog default | 2,008 | 72 seconds |
| Blog extended | 2,646 | 95 seconds |
| Blog P99 | 4,136 | 149 seconds |
| Longest blog | 13,432 | about 8 minutes |
| LinkedIn default | 551 | 20 seconds |
| X default | 91 | 3 seconds |

`EXP-20261112-002` recorded a peak of 8,521 MiB GPU memory during the 2,800-token blog generations. Training peaks on this adapter family were about 12,000 MiB of 16,303 MiB. Inference at 4,000–13,000 tokens was not measured. The 72-second figure is the panel pace applied to a longer ceiling. It is not a new timed run.

## Context the ceiling actually needs

The training-style blog instruction is 82 tokens at its own P95. A 2,008-token blog ceiling then needs a context of 2,090 tokens. The architecture panel’s 2,048-token context is 42 tokens short of that pair. LinkedIn and X training prompts are 53 tokens, so their default ceilings need 604 and 144 tokens of context.

The deployed `generate.py` prompt is a different object. Measured with the same tokenizer, on one representative topic and an empty retrieval block:

| Layer | Tokens |
|---|---:|
| Persona summary from `data/persona_profile.json` | 193 |
| Blog format block | 106 |
| LinkedIn format block | 149 |
| X thread format block | 185 |
| Full deployed prompt, no retrieval, blog | 432 |
| Full deployed prompt, no retrieval, LinkedIn | 475 |
| Full deployed prompt, no retrieval, X | 510 |
| A 5,000-character retrieval block (the `CONTEXT_MAX_CHARS` cap) | 1,042 |

A blog at the default ceiling plus the deployed prompt and a full retrieval block is 2,008 + 432 + 1,042 = 3,482 tokens of context. The longest authentic blog (13,431 body tokens) plus that same prompt and retrieval block remains under 16,384. The training window already covers the production ceiling, including prompt and retrieval overhead. A new training context is not justified by document length.

What does not fit is the panel inference window of 2,048 once the blog ceiling moves to 2,008 and the prompt is the deployed one. Production inference for the blog default needs a context of at least 2,440 tokens without retrieval and 3,482 with a full retrieval block. The extended blog ceiling raises those by 638 tokens.

## How to use the ceilings

Set `max_new_tokens` to the default column for ordinary requests. Use the extended column when the user asks for a long piece or the draft hits the default ceiling and the request warrants a continuation. Do not describe either number as the desired length in the prompt. The format profile can still ask for a shorter shape at inference time. `EXP-20261112-002` says a length sentence is a weak control, so a short format request should be treated as a preference, not as something the ceiling will enforce.

Keep 768, 320, and 160 on every comparison that is meant to be read against the October panel. Report production ceilings separately, as this note does.
