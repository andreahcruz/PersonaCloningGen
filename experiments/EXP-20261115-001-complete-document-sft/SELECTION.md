# Design A selection

Checkpoint 250 stays the retained adapter. The Design A adapter is preserved at `adapter/checkpoint-164` and is not selected.

The rule was written in `config/selection_policy.json` before training and before scoring. A style improvement requires the paired interval to lie entirely closer to the author. An interval that contains zero is not treated as a match. Perspective, task adherence, calibrated writing, format, copying, and production-ceiling completion are guardrails.

## What was trained

One 164-step run. Rank 16, alpha 32, dropout 0, the seven Llama projections, NF4, BF16, AdamW 8-bit, learning rate 1e-4, cosine schedule, warmup `ceil(0.03 * 164) = 5`, token-mean assistant loss, no packing, context 16,384, batch 1, accumulation 16, seed 42.

The file is 1,630 complete blogs, 300 complete LinkedIn posts, and 694 complete X posts. No openings, no continuations, and no repeated source document. Supervised tokens were 2,190,077, matching the preflight. Every chat sequence fit in 16,384 tokens, every target matched the author text, and every target ended on the end-of-turn token.

The six omitted X posts are `x:14086`, `x:17166`, `x:12367`, `x:16142`, `x:18240`, and `x:19810` (13, 13, 14, 15, 15, and 15 supervised tokens). They are the shortest six X rows in the checkpoint-250 training file, with ties broken by source id. That list was fixed in EXP-20261114-005 before any Design A result existed. Visit order is a seed-42 shuffle written before the worker started. The 16 existing validation rows were monitored and were not part of the 2,624 visits. None of their source documents are in the training file, and no training document shares a group with a non-train admitted document.

The logged learning rate is the rate at the start of the logged step. It reaches 1e-4 on the step-6 log line, after five warmup updates, and the step-164 log line is 9.76e-9. This is the 164-step cosine, not the 250-step curve copied forward. Validation loss fell from 3.589 to 2.732. It was not used to choose the adapter. The saved weights are step 164. Reloading that checkpoint reproduced the step-164 validation loss. Its SHA-256 is `ec35083a4b7acdcebaeb23772641049ad8ae66a3e892c7175f9bf78c01d75699`. Checkpoint 250 is unchanged at `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

Training took 2,960 seconds. The GPU peaked at 11,281 MiB of 16,303. Available RAM fell to 181 MiB near the end, and the run still finished. Disk stayed above 15 GB.

## Frozen comparison

The new adapter was generated with the same gold topics, one-line instructions, seed formula, decoding settings, and October budgets as checkpoint 250. The checkpoint-250 drafts are the arm B rows from EXP-20261114-004 and were not regenerated. Paired differences are Design A minus checkpoint 250, clustered by topic, 2,000 bootstrap resamples, seed 42. A positive style or perspective difference is farther from the author. A positive task, writing, or completion difference is higher.

| Metric | n | Mean difference | 95% interval |
| --- | ---: | ---: | --- |
| Style | 90 | +0.057 | [+0.023, +0.093] |
| Perspective | 90 | +0.005 | [−0.098, +0.099] |
| Task adherence | 120 | −0.016 | [−0.029, −0.003] |
| Writing quality | 120 | −0.118 | [−0.219, −0.006] |
| Completion, frozen budgets | 120 | +0.017 | [−0.083, +0.117] |
| Format pass | 120 | 0 | [0, 0] |
| Copy pass | 120 | 0 | [0, 0] |

Mean style distance is 0.625 against 0.568 for checkpoint 250. The writing judge passed `writing_order_holds`, so the writing score is the calibrated selector score. Mean writing is 3.101 against 3.219. Copy failures are zero.

Format findings:

- Style is farther on LinkedIn (+0.115, interval excludes zero). Blog and X intervals contain zero.
- Perspective is farther on X (+0.140, interval excludes zero). The blog and LinkedIn intervals contain zero, and both point estimates are closer.
- Task adherence is lower on X (−0.024, interval excludes zero). The other formats contain zero.
- Blog writing is +0.028 and its interval contains zero. The pooled writing drop is not a blog-only effect.
- Frozen completion does not show a supported change in either direction.

The fixed-length style diagnostic scores the first 100 words with the same style profile. Fifty-five blog and LinkedIn drafts were long enough on both sides. The paired difference is +0.046, interval [−0.010, +0.100]. That interval contains zero, so it does not establish a fixed-length difference. It also does not reverse the full-text style result.

## Production ceilings

This block is separate from the frozen completion numbers. Both adapters used the same prompts and seeds with ceilings of 2,008, 551, and 91 new tokens. Context for this block was 4,096. The historical ceilings were not changed.

| Format | Adapter | EOS | Cap | Sentence-final | Median words | Inside authentic IQR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Blog | Design A | 29 | 1 | 19 | 873 | 14/30 |
| Blog | Checkpoint 250 | 25 | 5 | 13 | 982 | 12/30 |
| LinkedIn | Design A | 19 | 11 | 9 | 360 | 8/30 |
| LinkedIn | Checkpoint 250 | 18 | 12 | 14 | 400 | 3/30 |
| X | Design A | 9 | 21 | 6 | 67 | 6/30 |
| X | Checkpoint 250 | 5 | 25 | 4 | 67 | 2/30 |

Authentic medians are 526 blog words, 118 LinkedIn words, and 22 X words. Both adapters still write longer than those medians. The paired sentence-final difference is +0.033, interval [−0.078, +0.144]. That does not establish a completion gain. The early-EOS flag at half of 2,008 tokens is not used as evidence of a short stop.

## Decision

Design A does not clear the style rule: the style interval lies entirely farther from the author. It also misses two guardrails. Task adherence is lower by a paired interval that excludes zero. The historical retrieval drop that excluded zero was −0.032; this drop is −0.016, and the pre-registered rule still treats an interval entirely below zero as a miss. Calibrated writing is lower by an interval that excludes zero. Perspective’s pooled interval contains zero, which neither accepts a perspective gain nor calls the adapters equivalent. Production-ceiling completion, format, and copying do not add a further miss.

## What this comparison can support

Design A changes more than the task mix. Against checkpoint 250 it also changes supervised-token exposure (2,190,077 versus 2,986,457), the optimizer horizon (164 versus 250), the cosine schedule, source-document repetition, complete-article coverage, and six short X rows. The result is evidence about this complete-document run under that shorter schedule. It does not isolate opening or continuation tasks. A worse style result leaves their contribution to checkpoint 250 unresolved.
