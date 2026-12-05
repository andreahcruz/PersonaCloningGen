# Why 15 of 150 pairs passed

The recorded labels stay as they are. This note reads the saved pairs and the checks in `config/verify_pairs.py`. It does not relabel them and it does not train.

The first draft was already 15 suitable, 102 questionable, and 33 unsuitable. The one allowed repair ran on 21 pairs. Six stayed unsuitable, 13 stayed questionable, and 2 moved from unsuitable to questionable. None became suitable. After repair the counts are 15, 104, and 31.

| Format | Suitable | Questionable | Unsuitable |
| --- | ---: | ---: | ---: |
| Blog | 5 | 32 | 13 |
| LinkedIn | 2 | 41 | 7 |
| X | 8 | 31 | 11 |

On the 135 pairs that missed the suitable label, the checks fired this often. A pair can fail more than one.

| Check | Pairs |
| --- | ---: |
| Capitalized-token overlap under 0.50 | 97 |
| Shared word run of 11–17 | 37 |
| Shared word run of 18 or more | 22 |
| Paragraph count differs by more than 2 | 39 |
| Number overlap in the soft band | 20 |
| Word ratio outside 0.80–1.25 but inside 0.67–1.50 | 14 |
| Number overlap under 0.50 with at least 3 numbers | 7 |
| Rewrite does not end on a sentence | 7 |
| Negation count differs by more than 2 | 5 |

Sixty of those 135 pairs trip one check, 45 trip two, 23 trip three, and 7 trip four or five. Paragraph count is recorded and is not part of the label.

The single largest label cause is the capitalized-token rule. Forty-three pairs fail that rule and no other labeling rule: 8 blog, 17 LinkedIn, 18 X.

## What each gate is for

The word-ratio bands are a length control. The outer band, 0.67–1.50, is a hard screen against summaries and expansions. The inner band, 0.80–1.25, is a conservative preference. Median ratio on all 150 pairs is 1.00, so length is not why acceptance is 10%. Fourteen pairs sit only in the outer band. Relaxing the inner band would add a modest number and would not admit a summary.

The shared-run caps are the style-isolation test. A run of 18 or more means the rewrite kept a long stretch of the author’s wording. That is a real failure of the contrast, even when the facts match. Twenty-two pairs are in that state. A run of 11–17 is the same problem, one step milder. Those 37 should stay out. Relaxing this gate would admit copies.

The number Jaccard is meant to catch changed figures. It also rejects notation. `blog-013` writes `$200k` as `$200,000`. `blog-026` writes `$250` and `$800` as `$250,000` and `$800,000`. `x-017` writes `30` as `thirty`. Those are the same figures. The same check misses some real changes, because `$4` in `blog-015` reuses a digit that was already present, and `100x` in `blog-027` is not tokenized as a number. Seven pairs miss the hard number floor. Twenty more miss the soft floor. Some of those are notation, and some drop a percent or a year. The floor should stay. A later check can treat `$200k` and `$200,000` as the same token. It should not ignore a missing percent.

The entity Jaccard is a heuristic, not a name check. The pattern takes every capitalized span, including words that start a sentence, and glues them across punctuation. On `blog-017` the companies and people are still there: Sam Blond, Jason Lemkin, Toast, Databricks, Wiz, Colin Yasukochi, and the $32 billion figure. The pair is questionable only because the span overlap is 0.35. On `blog-027` the argument is the same and the rejection is the same rule, while the rewrite also softens `100x` to “significantly more difficult.” Dropping this rule would not, by itself, admit a contradiction. Keeping it is what produces most of the 10% rate.

The negation cap and the sentence-final rule are small. Five pairs move the negation count by more than 2. Seven rewrites fail the ending test. Several of those endings are a URL or an ellipsis copied from a source that already ended that way, as in `x-017` and `x-037`. A cut in the middle of a sentence should stay excluded. An ellipsis that was already in the source should not decide the pair.

## What the text itself shows

I read 10 suitable pairs, 17 questionable pairs, and 15 unsuitable pairs, including blog, LinkedIn, and X. The judgments below are that reading. They are not a second automatic label and they are not human ground truth for the other pairs.

Suitable pairs such as `blog-007`, `linkedin-002`, and `x-008` keep the claim, the counts, and the names, and they move the cadence. They also pick up the rewriter’s register: “It is only applicable,” “However,” and “However, until then.”

Questionable pairs split three ways.

- `blog-017` and `blog-027` are the entity rule firing on a paraphrase that still says the same thing.
- `blog-013` is a notation mismatch of the same dollar amount.
- `blog-015` adds “a $4 offering,” which the source does not say. `blog-031` drops the $400 million ARR and the 20% growth rate. Those two are real content changes and stay out.

Unsuitable pairs are mostly copies or cuts. `blog-009` and `blog-016` keep the facts and keep long runs of the original sentences, so they do not isolate voice. `blog-005` is both a near-copy and a meaning change: “so many brain cells” becomes “so much less mental effort.” `linkedin-015` stops before item 6 of a list the source had already numbered through 6.

## Rewriter artifacts

Across all 150 pairs, “However” appears in 2 authentic texts and 56 rewrites. “It is” appears in 0 and 10. “Additionally” appears in 0 and 7. A line beginning “So” appears in 11 authentic texts and 0 rewrites. Ellipses appear in 47 and 12. Em dashes appear in 40 and 13. A discriminator can separate these sides by those habits. That separation does not require any knowledge of the author. The suitable pairs carry the same habits.

## Salvage without new text

Removing only the capitalized-token rule, and leaving every other labeling rule in place, would move 43 questionable pairs onto the suitable side. With the existing 15, that is 58 pairs, 44 in the training families and 14 in the development families. By format that is 13 blog, 19 LinkedIn, and 26 X. Training families would hold 8 blog, 14 LinkedIn, and 22 X.

That 43 is the count of a heuristic change. It is not a claim that all 43 were read and cleared. The pairs with a dropped percent, an added figure, or a shared run above 10 stay excluded. Fifty-nine other non-suitable pairs are in that excluded set because of wording overlap alone. The 58-pair pool would still be separable by “However,” the missing em dash, and the missing ellipsis. It is large enough to study, and it is not a clean style contrast.

## Next experiment

Run a small rewrite pilot. Do not train, and do not regenerate all 150.

Use 20 of the authentic passages already saved here, with the same family split. Change one thing in the negative: reject a draft that introduces a connective the source did not use, including “However,” “Additionally,” and “It is,” or that keeps a word run longer than 10. Keep the number notation of the source. Read those 20 before any larger batch.

The current 15, and the 43 held back by the entity rule, can be the worksheet for that reading. They should not be the training set while the connective artifact is this common.
