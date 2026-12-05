# Authentic writing length analysis

Question: how long are Jason Lemkin’s complete X posts, LinkedIn posts, and blog articles, in characters, words, and Llama 3.1 tokens, and do those complete documents fit the current 16,384-token training context?

No training run, evaluator, or frozen file was changed. Distributions are in `CORPUS_LENGTH_DISTRIBUTIONS.csv`. The machine-readable record is `metrics/length_analysis.json`.

## Measurement

Command:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/analyze_lengths.py
```

Tokenizer: `host_finetune/output/lemkin_lora_relabel`, `tokenizer.json` SHA-256 `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b`. This is the pin used by the November training runs. The recorded base snapshot is `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. `model_max_length` was raised so the tokenizer did not truncate.

Definitions:

- Words are whitespace-separated tokens, the same count as the cleaned-source word floor (50 words for blog and LinkedIn, 12 for X).
- Body tokens are the document alone, `add_special_tokens=False`.
- Chat tokens are `apply_chat_template` on the user instruction plus the full document as the assistant. The template inserts Llama 3.1’s default system block. The rendered string is tokenized with `add_special_tokens=False`.
- Supervised tokens are the assistant span, including the final `<|eot_id|>` (token id 128009). On every eligible complete document this span is the body plus that one end-of-turn token.
- Prompt tokens are the chat prefix before the assistant body. They are the instruction and template overhead, not part of the author’s text.
- Percentiles use the same nearest-rank rule as `EXP-20261108-011`: `ceil(p/100*n) - 1` on the sorted values. Standard deviation is the population standard deviation.
- A decode check on 27 documents, including the longest, reproduced the stripped source body from the supervised token span and found a single end-of-turn token. There were no decode failures.

Eligible means at or above the word floor and non-empty. That is the same 24,235-document denominator as the November length audit: 3,466 blogs, 809 LinkedIn posts, and 19,960 X posts.

Source hashes, unchanged by this run:

| File | SHA-256 |
|---|---|
| `data/cleaned/jasonlemkin_blog.jsonl` | `07dc0623f567ec5e05cee71b3577e62be143ddf651bec4257b9955593f2a7bab` |
| `data/cleaned/jasonlemkinlinkedin.jsonl` | `da4361c56f93820291fb583d3386e7a211aadaf9e66d8d0a971873a9920ccbf2` |
| `data/cleaned/jasonlk_originals.jsonl` | `e779f42fbb951d6ea4da9e8e35862563bd267d0fb635c2619aefb1ba593770c5` |
| Admitted documents | `a953f84ece3cda67cf2d4ea5b9d7f938be202f8491f46aa6bbee4d96f5b1f441` |
| Checkpoint-250 execution file | `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922` |
| October relabel rows | `1231835ecc5dcb608fefa0357d325affb2afbdc3aeade2a63b1dc42b2920897b` |

## Authentic complete documents

These rows are one cleaned source line each. Repeated training views are not included. A second population drops extra copies of the same whitespace-normalized text. For blogs and LinkedIn the percentiles do not move. For X, unique-text body-token percentiles stay at the same p50 and move by one or two tokens at p90 and above.

### Blog — 3,466 eligible documents, all 3,466 cleaned rows

Every cleaned blog is at or above 50 words. All 3,466 have a title, date, and URL. Two normalized texts occur twice, so the unique-text count is 3,464.

| | chars | words | body tokens | chat tokens | prompt tokens |
|---|---:|---:|---:|---:|---:|
| Mean | 4,140 | 709 | 975 | 1,044 | 68 |
| Std | 3,841 | 627 | 846 | 848 | 7 |
| Min | 286 | 51 | 80 | 135 | 49 |
| P25 | 1,801 | 325 | 450 | 521 | 63 |
| P50 | 2,932 | 526 | 718 | 788 | 67 |
| P75 | 4,938 | 865 | 1,196 | 1,262 | 72 |
| P90 | 8,938 | 1,446 | 2,007 | 2,078 | 77 |
| P95 | 11,885 | 1,926 | 2,645 | 2,716 | 82 |
| P99 | 18,119 | 3,004 | 4,135 | 4,192 | 89 |
| Max | 55,313 | 10,557 | 13,431 | 13,494 | 102 |

A typical article is 325–865 words and 450–1,196 body tokens. The long tail is real: 10 percent are longer than 2,007 body tokens, and the longest chat sequence is 13,494 tokens.

### LinkedIn — 809 eligible documents from 2,006 cleaned rows

1,197 cleaned posts are below the 50-word floor and are excluded from the distribution. Fifteen normalized texts are duplicated somewhere in the 2,006 rows. Among eligible posts the unique-text count is 805. There is no title field. Fourteen rows have a URL.

| | chars | words | body tokens | chat tokens | prompt tokens |
|---|---:|---:|---:|---:|---:|
| Mean | 932 | 169 | 235 | 289 | 53 |
| Std | 745 | 130 | 197 | 197 | 0 |
| Min | 230 | 50 | 53 | 107 | 53 |
| P25 | 384 | 69 | 95 | 149 | 53 |
| P50 | 647 | 118 | 161 | 215 | 53 |
| P75 | 1,187 | 219 | 292 | 346 | 53 |
| P90 | 2,215 | 394 | 550 | 604 | 53 |
| P95 | 2,791 | 469 | 674 | 728 | 53 |
| P99 | 2,964 | 529 | 910 | 964 | 53 |
| Max | 2,975 | 579 | 1,099 | 1,153 | 53 |

Prompt length does not vary because these posts have no title. The training instruction is the fixed fallback “a SaaS founder takeaway.”

The character maximum is 2,975, and 25 posts are at least 2,900 characters. The right tail is compressed against that edge. No row ends in the literal marker “see more.” This is consistent with a scrape ceiling near 3,000 characters, and it is not proven without the pre-clean source HTML. Long LinkedIn posts in this file should be treated as possibly incomplete.

### X — 19,960 eligible documents from 24,277 cleaned rows

4,317 cleaned posts are below the 12-word floor. Eligible unique normalized texts: 18,892. Across the whole cleaned file, 636 normalized texts occur more than once and account for 1,206 extra rows. Keeping one copy does not change the body-token median (40) and changes p95 from 90 to 88.

| | chars | words | body tokens | chat tokens | prompt tokens |
|---|---:|---:|---:|---:|---:|
| Mean | 184 | 30 | 50 | 104 | 53 |
| Std | 216 | 38 | 56 | 56 | 0 |
| Min | 45 | 12 | 12 | 66 | 53 |
| P25 | 110 | 17 | 29 | 83 | 53 |
| P50 | 143 | 22 | 40 | 94 | 53 |
| P75 | 214 | 34 | 58 | 112 | 53 |
| P90 | 273 | 47 | 75 | 129 | 53 |
| P95 | 292 | 53 | 90 | 144 | 53 |
| P99 | 850 | 152 | 219 | 273 | 53 |
| Max | 5,449 | 960 | 1,507 | 1,561 | 53 |

A typical post is 17–34 words and 29–58 body tokens. The p99 post is 219 body tokens, and one post reaches 1,507. The fixed prompt is “a sharp SaaS observation,” so the 53 prompt tokens are template and instruction overhead on every row.

## Body tokens and template overhead

For every eligible document, supervised tokens equal body tokens plus one. That extra token is `<|eot_id|>`. Chat tokens equal prompt tokens plus supervised tokens.

| Format | Mean body | Mean prompt overhead | Mean end-of-turn | Mean chat |
|---|---:|---:|---:|---:|
| Blog | 975 | 68 | 1 | 1,044 |
| LinkedIn | 235 | 53 | 1 | 289 |
| X | 50 | 53 | 1 | 104 |

Blog prompt length varies with the title (49–102 tokens). Social prompt length does not, because the instruction does not name the post.

## Context window

Training capacity is 16,384 tokens, including the instruction, the default system block, the document, and the final end-of-turn token. The check used the current complete-document instruction (`Write a blog post / a LinkedIn post / an X post in the style of Jason Lemkin about: …`).

Zero eligible blog, LinkedIn, or X documents exceed 16,384. The longest blog chat sequence is 13,494 tokens, leaving 2,890 tokens of headroom. The longest LinkedIn chat sequence is 1,153. The longest X chat sequence is 1,561.

A proposed complete-document wording, measured on the 30 longest documents of each format, adds 6 or 7 tokens to the current chat length. None of those 90 longest documents cross 16,384.

No eligible document in these three formats needs to be segmented to fit training. The 20 admitted training blogs that the opening/continuation splitter cannot cut are a sentence-boundary issue, not a context issue. They already fit as whole articles.

YouTube transcripts are outside this three-format set. The earlier audit measured transcript chat lengths up to 23,114 tokens, above 16,384. That exception does not apply to the blog, LinkedIn, or X files measured here.

## Admitted training pool versus the full corpus

Admission is the EXP-20261111-007 gate: resolved ownership, gold-family exclusion, prior quarantine, authorship, and the other documented filters. Counts below are eligible documents that also appear in `admitted_documents.jsonl`.

| Split | Blog | LinkedIn | X |
|---|---:|---:|---:|
| Train | 1,642 | 458 | 8,741 |
| Validation | 546 | 85 | 1,173 |
| Test | 540 | 83 | 1,166 |
| Admitted total | 2,728 | 626 | 11,080 |

The training blogs are longer than the corpus. Admitted-train blog body tokens have mean 1,276, p50 997, p90 2,435, and the same maximum, 13,431. The full-corpus p50 is 718. Checkpoint 250 did not train on a random article. It trained on a longer slice of the article pool.

Admitted-train LinkedIn body tokens: mean 247, p50 167, p90 589, max 874. Admitted-train X body tokens: mean 45, p50 35, p90 68, max 998. The X training pool is slightly shorter than the eligible corpus.

## Checkpoint 250 execution file

`experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl` has 4,016 rows: the 4,000 training visits plus 16 validation rows (9 blogs and 7 X posts). Training rows:

| Task | Rows | Supervised tokens | Mean supervised tokens |
|---|---:|---:|---:|
| Complete article | 1,600 | 2,047,689 | 1,280 |
| Opening | 800 | 226,859 | 284 |
| Continuation | 600 | 603,320 | 1,006 |
| Complete X post | 700 | 32,112 | 46 |
| Complete LinkedIn post | 300 | 76,477 | 255 |
| Training total | 4,000 | 2,986,457 |  |

The 2,986,457 figure matches the token count recorded for the finished 250-step run. Validation rows add another 6,904 supervised tokens and are not part of that training total.

Complete-article targets match the parent document text on all 1,600 rows. Their word distribution (mean 927, p50 725, p95 2,187) is the admitted-train article distribution, not the shorter full-corpus distribution.

Openings are fragments. Target words have mean 201 and p50 208, against parent articles whose median body length is 997 tokens. No opening span covers the parent. Continuations are the remaining suffix through the last detected sentence: mean 732 words and 1,006 supervised tokens, against parent body-token median 1,003. No continuation span is the whole parent. Continuation targets end at the article’s last sentence boundary, so their end-of-turn label is the authentic article ending given a quoted prefix. Opening end-of-turn labels are the end of the requested section.

## October relabel rows

`experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl` has 26,545 rows and 18,101 distinct source lines. Output-token lengths:

| Source | Role | Rows | Mean | P50 | P95 | Max |
|---|---|---:|---:|---:|---:|---:|
| Blog | unchanged | 626 | 285 | 293 | 395 | 435 |
| Blog | opening | 2,248 | 318 | 354 | 406 | 437 |
| Blog | continuation | 8,677 | 227 | 254 | 385 | 445 |
| LinkedIn | unchanged | 663 | 156 | 134 | 329 | 415 |
| LinkedIn | opening | 137 | 343 | 375 | 416 | 426 |
| LinkedIn | continuation | 157 | 168 | 162 | 360 | 424 |
| X | unchanged | 13,773 | 44 | 37 | 83 | 394 |
| X | opening | 98 | 144 | 58 | 397 | 414 |
| X | continuation | 122 | 145 | 110 | 355 | 414 |
| YouTube | opening or continuation | 44 | — | — | — | 408 |

Whole X posts in that file resemble the authentic X distribution (median 37 output tokens versus 40 body tokens). Whole blogs do not. The 626 unchanged blog targets top out at 435 tokens, below the authentic blog median of 718. Long articles were stored as openings and continuations whose outputs also stop near 400 tokens. The October adapter was supervised on short blog pieces. Checkpoint 250 was supervised on complete articles whose median supervised length is 1,000 tokens.

## Anomalies

- X `is_reply` and `is_repost_or_quote` exist on all 25,997 raw rows and all 24,277 cleaned rows, and both flags are false on every row. This corpus cannot separate replies or reposts. One X row is authorship-uncertain. Twenty-one eligible posts match a thread marker (`thread` or a leading `1/`).
- Eligible X posts ending in an ellipsis: 3,296. Their body-token median is 57, against 40 for the format. They are longer fragments or rhetorical ellipses, not the short posts.
- LinkedIn authorship inside the eligible 809: 374 confirmed target, 387 target-author text that mentions someone else, 48 explicit other authors. The other-author rows are not in the admitted pool. Admitted training LinkedIn is the authorship-filtered subset.
- Blogs: 3,378 ordinary source records, 53 uncertain, 26 collaborative, 9 explicit other bylines. Uncertain, collaborative, and third-party rows are withheld from admission. Six blogs end in an ellipsis. None end in “see more.”
- Promo or event language: 244 blogs, 30 eligible LinkedIn posts, 481 eligible X posts. Those subsets run longer than the format median (blog body-token median 1,170 versus 718).
- No eligible document contains a literal chat control token that broke the template parse.

## What the lengths imply

Authentic blog length and the frozen 768-token generation budget are different objects. The budget sits between the corpus median (718 body tokens) and the upper quartile (1,196). It is also below the median article checkpoint 250 actually trained on (about 1,000 supervised tokens). Authentic X length and the frozen 160-token budget are the opposite case: 160 tokens covers 98.5 percent of eligible X body lengths, while a typical post is 40 body tokens. LinkedIn sits in between. Those comparisons are in `GENERATION_BUDGET_RECOMMENDATIONS.md`.
