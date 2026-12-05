# Prompt-target overlap audit

The rule lives in `experiments/EXP-20261111-007-multitask-preparation-repair/config/repair.py`. It is the same 12-word test introduced as `title_duplicates_supervised_span` in EXP-20261111-006. `overlaps()` flags a blog when any 12-word span of the instruction also appears in the body. The instruction is `Write a blog post in the style of Jason Lemkin about: {title}`.

The original comment says not to use a slice of the target as the topic. That concern is real for a prompt built by copying the start of the answer. It is not what happened here. These prompts use the publication title. The match is the title's own 12-word spans appearing again in the article.

Of the 448 flagged blogs, every shared 12-word span is contained in the title. None of the matches is the instruction boilerplate ("Write a blog post in the style of Jason Lemkin about") sitting inside the body. The rule does not detect malformed chat boundaries, evaluation-set leakage, or a second copy of source metadata. It detects the article repeating its own title.

379 blogs open with that title as the first line. 69 others contain a 12-word title span later in the body, often because the first line differs slightly in wording. Removing the first line would clear the overlap for the 379 heading cases, and the remainder would still be at least 50 words. That cut is not justified. The first line is the published question or heading, especially on Dear SaaStr posts. Deleting it would remove author prose rather than scraper boilerplate. The corrected contract keeps the authentic body.

## Counts, without double-counting

| Disposition | Blogs |
| --- | ---: |
| Flagged `prompt_target_overlap` | 448 |
| Recoverable, authentic body kept | 434 |
| Left out | 14 |

The 14 left out are disjoint:

- 4 gold-family records
- 3 confirmed third-party bylines
- 3 trailing-ellipsis reviews
- 2 uncertain authorship records (`blog:830`, `blog:1701`)
- 2 near-duplicates at word-trigram cosine of at least 0.80: `blog:797` is held in favor of `blog:753`, and `blog:1432` is held in favor of `blog:1570`

438 of the 448 had no other ledger reason. The two authorship holds and the two near-duplicates come from that group. The other 10 already carried a second ledger reason. No clean sibling had been excluded only because a family member failed this overlap test.

434 recoverable blogs are 215 historical train, 108 validation, and 112 test. 384 start with "Dear SaaStr". The already trained set of 2,721 contains 229 Dear SaaStr posts, so the omitted set is mostly more of that question-and-answer format, plus 50 other articles. Median length is 419 words. The longest recovered sequence is 3,824 tokens, under the 16,384 limit.

Representative heading, `blog:423`: the title and the first line are both "Dear SaaStr: What Are Your Top Tips For Hiring Our First Few Sales Reps?" and the essay begins on the next line. Representative in-body title, `blog:24`: the body starts with a different sentence, and the long title also occurs in the article. Both stay intact.
