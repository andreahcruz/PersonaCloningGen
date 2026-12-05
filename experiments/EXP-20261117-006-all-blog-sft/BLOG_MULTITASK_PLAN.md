# Blog multitask plan

Frozen before training. Manifest SHA-256 `91376bc3dd215f1996732a10db807dc8ffd361519bc743ca565dd4ed3e234d6e`.

Eligible authentic blogs: 2721. Each one is one complete-article visit. The target is the original body.

Openings: 1361, half of the eligible blogs, rounded half up, chosen by SHA-256 of `opening|id` among blogs with a natural sentence boundary.
Continuations: 1020, 0.375 of the eligible blogs, rounded half up, chosen by SHA-256 of `continuation|id`.

Both cuts use the checkpoint-250 boundary rule: one opening and one adjacent continuation, each side at least 40 words, preferring a cut before a newline, closest to character offset 1,200. The target is that exact span.

Order inside each 16-example window, skipping a task when its queue is empty:

complete, complete, opening, complete, continuation, complete, opening, complete, complete, continuation, complete, opening, complete, continuation, complete, opening.

That pattern is 9 complete, 4 opening, and 3 continuation visits.

| | Checkpoint 250 executed | This run |
| --- | ---: | ---: |
| Complete blogs | 1,600 | 2721 |
| Openings | 800 | 1361 |
| Continuations | 600 | 1020 |
| LinkedIn visits | 300 | 0 |
| X visits | 700 | 0 |
| Supervised tokens | 2,986,457 | 3843024 |
| Optimizer steps | 250 | 319 |
| Warmup steps | 8 | 10 |

This run has more blog coverage, more blog tokens, more optimizer updates, a longer cosine schedule, and no social tasks. Those changes travel together.

Peak learning rate 1e-4. Cosine. Warmup is ceil(0.03 × 319) = 10. Seed 42. No packing.
