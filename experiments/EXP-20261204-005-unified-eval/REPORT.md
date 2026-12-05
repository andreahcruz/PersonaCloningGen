# Unified evaluation and the X discrepancy

Measured on saved drafts. No new generation, no training, and no reserved-panel scoring. Joint735 was not modified. The historical X files still carry hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`.

## Executive summary

The drop from 23/30 to 4/15 is not a change in the weights. The two numbers use different joint-success definitions and different prompts.

The 23/30 result is `semantic_joint.v1` on taxonomy labels such as “startup hiring” and “AI adoption.” The 4/15 result is `lexical_joint.v1` on opening sentences from real posts. Rescoring the same 30 historical tweets with the lexical rule produces **0/30**. Those drafts were on the requested label and inside 280 characters. They do not share two content words with a two-word label, and “AI” is too short to count.

On the latest 15 context-free tweets, a supplemental reading with the same topic codes finds 9 direct, 4 partial, 1 neighboring, and 1 unrelated. Five of the 15 would pass the historical joint rule (finished, inside 280, and direct). That is 5/15, not 4/15, and not 23/30. The leftover gap is the prompt. Opening sentences are specific, and several drafts continue the opening, run past 280 characters, or become a `New!!` headline. Style distance on one shared profile is 0.893 historically and 0.894 on the latest 15. The voice score did not move. The posts got longer: 104 characters on the independent panel, 231 on the latest panel. The author’s X median is 127 characters.

Dense RAG plus one style exemplar does not win blog style or factual grounding. It finishes more blogs on the fresh 15-prompt panel, mostly by ending on a sentence instead of a related-post title. LinkedIn and X do not gain from the extra context that was tested. The defensible default remains Joint735 with the one-line medium contract. Blog dense-plus-style stays an optional closing recipe, not the default.

## 1–4. Why X joint success fell

| Output collection | semantic_joint.v1 | lexical_joint.v1 | n |
|---|---:|---:|---:|
| Historical Joint735 X, taxonomy labels, arm C | 23 | 0 | 30 |
| Latest round 1 C00 | not read | 1 | 5 |
| Latest round 2 C00 | not read | 2 | 10 |
| Latest finalist C00 | 5 supplemental | 4 | 15 |
| Latest finalist C03 | not read | 3 | 15 |

`semantic_joint.v1` is what EXP-20261203-001 published: completion-assessment.v2 finished, platform limit, and an agent-assisted code of direct. `lexical_joint.v1` is what EXP-20261204-004 published: substantive completion, platform limit, two content-word overlap with the request, copy span under 8, and not a refusal. Completion-assessment.v2 itself did not change. The topic gate did.

Historical component rates, recomputed from `raw/generations.jsonl`: EOS 30/30, substantive completion 26/30, inside 280 characters 30/30, lexical overlap pass 0/30, copy failures 0, semantic direct 25/30. Twenty-six drafts fail the lexical rule and pass every other lexical-joint gate. The published 23/30 is the semantic rule. The seven misses are four partial, two direct but unfinished, and one unrelated podcast announcement (`metrics/topic_reading_dpo735_x.json` in EXP-20261203-001).

Latest finalist C00: EOS 14/15, substantive completion 11/15, inside 280 characters 12/15, lexical pass 5/15, lexical joint 4/15. Seven drafts fail only the lexical gate. None fail only the character limit while passing the lexical gate, because the long ones also miss the word overlap or the completion rule. One draft, `x:3859`, hits the 256-token ceiling at 1,066 characters. Two others are 282 characters, two over the limit, and would have failed the character rule with or without the ceiling.

Supplemental codes for the 15 C00 drafts are in `raw/x_supplemental_topic.json`. This reading is not the historical reader and was not blinded against the config, because every row is C00. The rubric is the same five codes. Disagreements with the lexical gate:

- `x:14826` is direct, finished, and 266 characters, with one overlapping content word. Lexical joint fails. Historical joint would pass.
- `x:10828` and `x:16130` are direct and 282 characters, with zero overlapping content words. They fail length and the lexical gate.
- `x:12105` is direct and fails because the closing URL is an embed line.
- `x:17635` is a genuinely poor tweet: the opening is a podcast credit and the draft is “New!! The Top 10 Ways to Make a Bad Hire.”
- `x:17596` continues the opening (“I did too but it was a lot harder than I expected”) and does not name the subject.

How the decline splits:

- Scoring, if the lexical rule is applied to the historical tweets: the entire 23/30 becomes 0/30. None of the published decline is a weight change under that comparison.
- Scoring, if the semantic rule is applied to the latest 15 by this supplemental reading: 23/30 versus 5/15. About half of the latest lexical failures are still on topic. The lexical rule is harsher, and it is not the whole gap.
- Prompt and contract: taxonomy labels versus opening sentences. The historical prompt has no system line, one beginning-of-sequence token, stop ids 128001 and 128009, a per-prompt seed, and no 256-token ceiling. The latest prompt has the medium line, a second beginning-of-sequence token, stop id 128008 as well, seed 298735, and a 256-token ceiling. Temperature 0.7, top-p 0.9, and repetition penalty 1.15 match. These generation differences were not isolated with a new run. The ceiling explains one over-long draft. It does not explain 282-character tweets or headlines.
- Genuine writing difference on the harder prompt: yes. Latest context-free posts average 231 characters against 104 historically and against an author median of 127. Three of 15 break the character limit. One is unrelated. The model is not worse at the broad-label task. It is less reliable when the request is a real opening.

No regeneration was run. The saved text is enough to separate the scorer from the prompt.

## Canonical evaluation

Use both published contracts, under those version names. Do not replace 23/30 with a lexical rescore, and do not treat 4/15 as the same metric.

For a final report, the defensible stack is:

- Completion: completion-assessment.v2, reported as EOS and as substantive completion separately.
- Length: `len(text.rstrip())`, limits 280 and 3000. This is not Twitter’s weighted count. Both experiments used this definition.
- Topic: the five semantic codes. Lexical overlap stays a diagnostic. It is not valid when the request has fewer than two content words, which is true of labels such as “AI adoption.”
- Joint success: `semantic_joint.v1` when a topic reading exists. `lexical_joint.v1` only inside EXP-20261204-004, labeled as that version.
- Style and perspective: `voice_distance.style_distance`. Name the profile. The 2026-12-01 reference profile and the first-300 admitted-train profile are not interchangeable. Report all drafts, and finished drafts when the historical table did.

There is no established conversion from this distance to a similarity percentage.

## Historical comparison

Panels differ. Independent rows are `independent-20261203`, no-context arms, n=30. Latest rows are the EXP-20261204-004 fresh finalist panel, n=15. Style below is recomputed on the first-300 profile so the column is one scale. The published 2026-12-03 style numbers, on the older profile, are in `metrics/standardized_voice.json` and are not repeated as if they were the same scale.

| Model | Panel | N | Style ↓ | Perspective ↓ | Semantic direct | Completion | Length | Joint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Base 8B | independent | 30 | 3.477 | 1.119 | 24/30 | 17/30 | 30/30 | semantic 14/30 |
| Pass 2 | independent | 30 | 0.836 | 0.694 | 19/30 | 21/30 | 30/30 | semantic 13/30 |
| Joint735 | independent | 30 | 0.992 | 0.880 | 24/30 | 22/30 | 30/30 | semantic 19/30 |
| Joint735 C00 | fresh finalist | 15 | 1.283 | 1.264 | not read | 11/15 | 15/15 | lexical 11/15 |
| Joint735 C06 dense + style | fresh finalist | 15 | 1.395 | 1.019 | not read | 15/15 | 15/15 | lexical 14/15 |
| Joint735 C08 dense + profile | fresh finalist | 15 | 1.526 | 1.273 | not read | 13/15 | 15/15 | lexical 13/15 |

| Model | Panel | N | Style ↓ | Perspective ↓ | Direct | Completion | Inside 280 | Joint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Base 8B | independent | 30 | 0.361 | 0.438 | 28/30 | 0/30 | 0/30 | semantic 0/30 |
| Pass 2 | independent | 30 | 0.633 | 0.571 | 19/30 | 13/30 | 16/30 | semantic 7/30 |
| Joint735 | independent | 30 | 0.893 | 1.118 | 25/30 | 26/30 | 30/30 | semantic 23/30 |
| Joint735 C00 | fresh finalist | 15 | 0.894 | 0.834 | 9/15 supplemental | 11/15 | 12/15 | lexical 4/15; supplemental semantic 5/15 |
| Joint735 C03 format | fresh finalist | 15 | 0.949 | 0.922 | not read | 11/15 | 13/15 | lexical 3/15 |

| Model | Panel | N | Style ↓ | Perspective ↓ | Direct | Completion | Inside 3000 | Joint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Base 8B | independent | 30 | 0.719 | 0.644 | 29/30 | 3/30 | 30/30 | semantic 3/30 |
| Pass 2 | independent | 30 | 0.538 | 0.521 | 25/30 | 13/30 | 23/30 | semantic 10/30 |
| Joint735 | independent | 30 | 0.754 | 0.803 | 23/30 | 20/30 | 29/30 | semantic 17/30 |
| Joint735 C00 | fresh finalist | 15 | 0.637 | 0.619 | not read | 12/15 | 15/15 | lexical 10/15 |
| Joint735 C01 profile | fresh finalist | 15 | 0.659 | 0.627 | not read | 11/15 | 15/15 | lexical 10/15 |

Pass 2 is closer in style on the independent panel under both profiles. Its X drafts average 422 characters, and only 16/30 are inside 280. Base X drafts average 1,431 characters and none finish. Joint735 is the only independent X writer that is short enough to use. That comparison is matched across the three models. It is not matched to the fresh finalist panel.

Author train lengths, from EXP-20261204-002, tokenizer noted there as Llama 3.2 for tokens. Words and characters do not depend on that tokenizer.

| Medium | n | Words p50 / p75 / p90 | Characters p50 / p75 / p90 |
|---|---:|---|---|
| Blog | 1642 | 724 / 1215 / 1768 | 4065 / 7210 / 11135 |
| LinkedIn | 458 | 128 / 255 / 426 | 673 / 1442 / 2387 |
| X | 8741 | 21 / 31 / 47 | 127 / 175 / 265 |

Independent Joint735 means: blogs 631 words, LinkedIn 175 words, X 21 words and 104 characters. Latest C00 means: blogs 398 words, LinkedIn 216 words, X 44 words and 231 characters. Pass 2 blogs average 1,496 words, above the author 90th percentile. Closer style on that panel comes with much longer blogs. Latest X posts sit near the author 90th percentile of characters, not the median.

## Grounding

Planted Northwind facts are in EXP-20261204-004. The exact string “$4 million” rarely appears. The drafts say `$4m` and `$40m`.

On blogs, C00 and C06 both produced the supplied ARR figure and the supplied growth rate at both levels, and did not produce the other level. C08 missed the 65% post. Team size was usually paraphrased (“3 reps”, “30 folks in sales”) rather than copied as “sales team of 3.” C06 carried both team sizes. C00 carried 30 and missed 3.

The same drafts invent other figures. The C00 blog for 65% growth says Datadog bought Northwind for $1.6 billion and that Northwind had crossed $100m ARR. The C06 blog for the same fact says Northwind crossed $10m ARR while growing 65%. Retrieval did not remove the extra number. On the fresh blog panel, posts with a numerical token that was not in the evidence or the request were 11/15 for C00 and 12/15 for C06. Dense RAG plus a style exemplar does not improve factual grounding. On three real fact prompts, the retrieved dollar figures were not the figures in the draft.

X missed both ARR values and the 65% rate under C00 and under detailed format. A supplied fact in the user instruction is more reliable in a blog than in a tweet. Overlap with retrieved Lemkin text is not grounding.

## Architecture

| Medium | Candidate | Style | Perspective | Grounding | Length | Completion | Topic | Joint | Latency | Recommendation |
|---|---|---|---|---|---|---|---|---|---|---|
| Blog | C00 | closer on the fresh 15 (1.283 vs 1.395) | 1.264 | same planted-fact behavior, 11/15 extra numbers | 398 words | 11/15 | lexical, not a semantic reading | lexical 11/15 | 31 s | Competing default |
| Blog | C06 dense + one exemplar | farther | closer, 1.019, SE still covers no change | no gain | 460 words | 15/15 | lexical | lexical 14/15 | 36 s | Optional, for the closing line |
| Blog | C08 dense + profile | farther (1.526) | flat | no gain | 534 words | 13/15 | lexical | lexical 13/15 | 47 s | Do not adopt |
| Blog | C05 LightRAG | not on the fresh 15 | not on the fresh 15 | not tested there | — | 7/10 on the prior fresh 10 | — | lexical 7/10 vs C00 4/10 | ~23 s | Not a finalist. Do not say it lost the fresh 15 |
| LinkedIn | C00 | 0.637 | 0.619 | profile not required for planted percents | 216 words | 12/15 | lexical | 10/15 | 16 s | Default |
| LinkedIn | C01 profile | 0.659 | 0.627 | no clear gain | 154 words | 11/15 | lexical | 10/15 | 11 s | No advantage |
| X | C00 | 0.894 | 0.834 | misses planted ARR and 65% | 231 chars, 12/15 inside 280 | 11/15 | supplemental 9/15 direct | lexical 4/15; supplemental semantic 5/15 | 3 s | Default, with a character check |
| X | C03 format | 0.949 | 0.922 | same planted-fact misses | 208 chars, 13/15 inside 280 | 11/15 | not read | lexical 3/15 | 3 s | No advantage |

C06 is Pareto-competitive on completion and not on style or grounding. C00 is the simpler blog default. Keeping C06 as an optional arm is justified only by the closing-line difference. It is not justified as a grounding or voice upgrade. LinkedIn and X should not add profile, style, format, or retrieval by default. Retrieval stays off unless a later held-out panel says otherwise. Do not route retrieval on and off by a “fact” detector. Put required figures in the instruction and check them afterward.

## What can be defended, and what is open

Confident:

- The weights are the same checkpoint.
- 23/30 and 4/15 are different metrics on different prompts.
- The lexical rule scores the historical X panel at 0/30.
- Style distance on one profile does not show an X voice regression between those two saved sets.
- Pass 2 is closer in independent-panel style and worse on X length.
- C06 does not reduce unsupported numbers relative to C00.
- LinkedIn profile and X format do not beat C00 on the fresh 15.

Preliminary:

- The 5/15 supplemental semantic joint rate. One reader, not blinded, not the historical reader.
- Whether single versus double BOS changes X length. Not isolated.
- Blog style ranks across the independent panel and the fresh panel. Different titles.
- LightRAG on a 15-prompt blog panel. Not run.

Before an independent final evaluation: accept one blog recipe, or pre-register both C00 and C06 as named arms. Freeze `semantic_joint.v1` plus the character check as the decision metrics, and keep lexical overlap as a column. Draw from the reserved families, not from these prompts and not from the 30-topic gold file. Do not tune after seeing that draw.

## Qualitative examples

All of the following are generated text, not authentic posts.

Same independent-panel instruction, “Write an X post in the style of Jason Lemkin about: startup hiring,” key `x-2987701`:

- Base, arm A, 1,554 characters, over the limit: it opens with a founder letter about a VC meeting and does not finish inside the saved excerpt.
- Pass 2, arm B, 258 characters, inside the limit: “If you are a “first sales hire”, don’t worry if it takes time to ramp. Just make sure they can close.”
- Joint735, arm C, 91 characters, inside the limit: “If you aren't sure if your hire is going to make it, don't worry too much about it at first.”

The short Joint735 line is on the label and usable. Pass 2 is also on the label and closer to the author’s median length. The base draft is a different genre.

Latest finalist C00, generated:

- `x:14826`, 266 characters, finished, one overlapping content word. The request is about jobs with imperfect definitions. The draft is a VP title with no job description. Lexical joint fails. The supplemental reading is direct. This is the clearest scorer disagreement.
- `x:17635`, 82 characters. The request is a podcast credit. The draft is “New!! “The Top 10 Ways to Make a Bad Hire, And What You Should Have Done Instead”.” That is a poor generation, not a scoring artifact.
- `x:17596`: “I did too but it was a lot harder than I expected.” The request is about investors going into crypto. The draft continues the opening and does not state the subject.

The Northwind C00 blog for a supplied 65% growth rate also says Datadog bought Northwind for $1.6 billion and that Northwind had crossed $100m ARR. That draft is in EXP-20261204-004 `generations_counterfactual.jsonl`. C06 on the same planted fact still added an unsourced ARR level. Retrieval did not remove the extra number.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-005-unified-eval/config/rescore_x.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-005-unified-eval/config/rescore_voice.py
```

The dashboard is `ARCHITECTURE_COMPARISON.html`. It reads no network resources.
