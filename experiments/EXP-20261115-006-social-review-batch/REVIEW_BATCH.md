# Review batch

The batch is ready for a person. No human decision has been recorded. Verifier acceptance is not approval.

## How to review

From the repository root:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261115-006-social-review-batch/review_server.py
```

Open `http://127.0.0.1:8765`. The page stays on this computer. Buttons, saving, and export are described in `REVIEW_INSTRUCTIONS.md`. Decision lines are described in `DECISION_FORMAT.md`.

## What was already labeled

The prior fresh audit had 103 verifier accepts. All 103 were in the requested classes and on the train split. One hundred were reusable: 60 LinkedIn and 40 X. Three were left out because their family was already in the batch: `linkedin:1160` shares a family with `linkedin:119`, `x:4565` with `linkedin:270`, and `x:1559` with `linkedin:754`. No new prompt was written to recover them.

## What was generated for this batch

| Stage | LinkedIn accepts | X accepts |
| --- | ---: | ---: |
| Reused from the prior audit | 60 | 40 |
| New labels, seed 601 | 90 | 46 |
| New labels, seed 602 | 0 | 14 |
| Batch | 150 | 100 |

Seed 601 drew 130 LinkedIn posts and 120 X posts and stopped at 86 X accepts because that draw ran out. Seed 602 drew 27 more unused X posts and added the last 14 accepts. The prompts were `social-label-v4` and `topic-verify-v1`, unchanged. The corpus was not labeled.

Candidate file SHA-256: `d5535a09b915fac400f31ec798b0b95800a587ceb551115e45ce15c7c32f437b`.

## What is in the 250 rows

| | LinkedIn | X |
| --- | ---: | ---: |
| Rows | 150 | 100 |
| Arguments | 135 | 25 |
| Anecdotes | 15 | 8 |
| Short observations | 0 | 56 |
| Questions | 0 | 11 |
| Post words, median (min–max) | 141 (50–520) | 27 (12–401) |
| Supervised tokens, median (min–max) | 173 (58–750) | 40 (15–617) |
| Topic words, median (min–max) | 6 (3–14) | 5 (3–12) |
| Supervised tokens, sum | 35,705 | 6,672 |

The 250 rows contain 42,377 supervised tokens. Twenty-eight X posts are under 20 words. They stayed in because a short post can still carry a topic.

## Source-family integrity

| Check | Result |
| --- | ---: |
| Train split | 250 |
| Other splits | 0 |
| Unique source ids | 250 |
| Unique families | 250 |
| Duplicate source ids | 0 |
| Near-duplicates inside the batch | 0 |
| Families that also appear in validation, test, or the gold-overlap block | 0 |
| Human decisions already stored | 0 |

Fourteen of these families also contain one of the 1,640 ordinary train blogs. That is shared train-family membership. It is not a validation or test leak.

## Content-type risks to watch

The last audit still found event listings, a hiring pitch, quotations, link titles, and a copied punch line among verifier accepts. This batch can contain the same kinds of mistakes.

A keyword scan, which is only a reminder, found:

- 10 posts with event or signup wording: `review-linkedin-006`, `review-linkedin-020`, `review-linkedin-041`, `review-linkedin-062`, `review-linkedin-085`, `review-linkedin-108`, `review-linkedin-126`, `review-linkedin-149`, `review-x-001`, `review-x-043`.
- 14 posts with a URL or the phrase "my answer to": `review-linkedin-016`, `review-x-017`, `review-x-034`, `review-x-037`, `review-x-043`, `review-x-052`, `review-x-069`, `review-x-074`, `review-x-080`, `review-x-085`, `review-x-087`, `review-x-093`, `review-x-094`, `review-x-097`.
- 0 posts matching the hiring phrases in that scan.

Reject those when the post is a listing, a pointer, or a topic that gives away the answer. Keep a short argument when the topic is fair.

## Review burden

Two hundred fifty decisions, at about a minute each, is about four hours. Progress saves on this machine and can be resumed. The review is not complete.
