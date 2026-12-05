# Are authentic-versus-generated pairs a style preference?

No training preference labels were written. The October evaluator was not run. One pair passed the automated gates below. That pass is not a human judgment that the authentic article should be preferred, and it is not a DPO example.

Counts under the stated checks: **1 suitable, 14 questionable, 9 unsuitable**, out of 24. Fifteen of the 24 pairs also have a numeric or year set that barely overlaps, including pairs whose other failures already made them unsuitable. The median longest shared word run is 4. Nothing in this pilot looks like a copy of the authentic article.

## What was compared

Each pair uses one admitted train blog, one family, and the contract line from `EXP-20261114-005`:

```text
Write a complete blog post in the style of Jason Lemkin about: {publication title}.
```

The authentic side is the admitted body, unchanged. The generated side is a new checkpoint-250 draft. No earlier file contained this prompt, this adapter hash, seed 42, and a 2,008-token ceiling for these 24 titles, so none of the drafts was reused. No base-model output uses this exact prompt, so no third arm was added. Retrieval was off.

The draw is not a random sample. Inside each title class and length third, families are ordered by `group_id`. The first pass prefers articles checkpoint 250 did not consume as a complete article. The second pass prefers articles it did consume. The result is 6 Dear SaaStr, 6 numbered or learnings, 6 first-person titles, and 6 other operator essays, with 8 articles in each length third. Seventeen of the 24 were complete-article visits in the checkpoint-250 training file.

## Who was excluded

The pool started at 1,642 admitted train blogs and 1,577 families. Fifty-six families have more than one admitted document and were dropped so a pair would have one article. Six hundred twenty single-document families do not end on a sentence and were dropped so the authentic side would be a finished piece. Four hundred twenty-five fall outside 400 to 1,600 body tokens. That band keeps the authentic article inside the 2,008-token generation ceiling used for checkpoint-250 contract drafts. Four hundred seventy-six families remained.

Validation and test blogs were not eligible. Their 1,083 group ids do not appear on the train blogs, so the split filter and the family filter agree. The 39 `gold_overlap_family` source URLs from `EXP-20261003-003` do not occur on an admitted blog line. The project's gold-field matcher, exact title or 8-word containment or token Jaccard at least 0.80, matched none of the single-document admitted train families. The 30 gold topics are not publication titles of the admitted blogs. The exclusion ran. It removed nobody from this pool because those families are not in it.

## How a pair was judged

These thresholds were fixed before the drafts were read for the write-up. They are heuristics.

A pair is unsuitable if title-content coverage is under 0.34, the word ratio is outside 0.45 to 2.2, the draft does not end on a sentence or hits the length ceiling, the longest shared word run is at least 20, or at least 8 percent of the article's word 8-grams appear in the draft.

A remaining pair is questionable if title coverage is under 0.60, the word ratio is outside 0.67 to 1.50, the shared run is at least 12 or the 8-gram rate is at least 0.02, the article has at least four numeric tokens and the numeric Jaccard is under 0.15, the draft opens "So I had" when the article does not, the surface voice features do not differ, or the gap is mainly length or numeric density.

Ending before half of the 2,008-token ceiling is recorded as `early_eos` and is not itself a failure. Twelve drafts did that. The project's own stop helper treats that flag as a budget fact, not as an unfinished sentence. A sentence-final end-of-sequence still counts as complete.

Perspective and rhetorical intent are `uncertain_not_measured` on every row. Numeric mismatch can be a paraphrase. The checks do not know whether a number is a different fact or a different wording.

## What the 24 rows did

| Result | Pairs | What failed |
| --- | ---: | --- |
| Suitable | 1 | Automated gates passed. Perspective was not measured. |
| Questionable | 14 | Length, numeric tokens, or both. One row is also under 0.60 title coverage. |
| Unsuitable | 9 | Seven drafts are not naturally complete, two of those hit the 2,008 ceiling. Two finished drafts are more than 2.2 times the article length. |

The suitable row is `pref-15`, `blog:591`, "Dear SaaStr: I've Bootstrapped to $3m ARR with Founder-Led Sales. Am I Ready to Hire a Full Time VP Sales?" Word ratio 0.81, title coverage 0.778, shared run 4 words, numeric Jaccard 0.333. It is one observation. It is not a training pair.

Copying is the check this pilot does settle. The longest shared run in the set is 11 words, on `pref-02`. No row reaches the copy threshold. Seventeen articles were in the checkpoint-250 article visits, and those drafts still do not paste the article. The model is writing a different piece under the title.

That difference is the problem for preference learning. Fifteen pairs have numeric Jaccard under 0.15 when the article has at least four numbers or years. Company ARR, dates, and counts are not the same on the two sides. Mean word ratio is 1.396, so the draft is often simply longer. Preferring the authentic text on these prompts would reward the article's particular facts, names, and length at least as much as its cadence. The surface openings do differ. That is not evidence the difference is authorial perspective rather than a different anecdote.

## Cost of this pilot

Sampling took 832.4 seconds. The process, including the 4-bit load, took about 858 seconds. Prompt tokens totaled 1,663. Generated tokens, including the stop token, totaled 25,997. The ceiling was 2,008 new tokens inside a 4,096-token context. Twenty-two drafts ended on an end-of-sequence token and two hit the ceiling.

Settings, the same contract settings as `EXP-20261114-005`: base `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, adapter SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, seed 42, temperature 0.7, top-p 0.9, repetition penalty 1.15, sampling on, retrieval off. The user message is the contract line. There is no custom system message.

## What this does not support

Do not build a DPO file from original-versus-generated articles. The pairs are too confounded, and the one row that passed the gates is not a validated preference. Do not treat these diagnostics as human labels. A later preference experiment would need a comparison in which the two texts answer the same factual demand and differ in voice. This pilot did not find that comparison in the title-matched articles.
