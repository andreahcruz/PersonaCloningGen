# Architecture comparison

New cells are EXP-20261114-004. Historical rows were not regenerated. Paired differences use the topic as the cluster, 2,000 bootstrap resamples, and seed 42. A positive style or perspective difference is farther from the author profile. A positive task, completion, format, grounding, or writing difference is higher. Talk has no style profile, so style uses 90 drafts and 30 topics. Missing values stay missing.

The 30-topic file has known training-family exposure (TASK-002, DEC-012). These are benchmark comparisons, not a fully independent test.

The October writing judge passed its existing order check (`writing_order_holds`) on this run, so writing is reported. The fixed-length style diagnostic was not recomputed: the saved historical rows do not carry it, and the Kevin reference checkout is not in this workspace.

## Established historical findings

These means are recomputed from the saved scored rows. They are not new results.

| Arm | Style (n=90) | Perspective (n=90) | Task (n=120) | Completion | Writing | Retrieval grounding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base, retrieval off | 1.043 | 0.998 | 0.743 | 0.375 | 3.578 | not applicable |
| Base plus train-only dense retrieval | 0.906 | 0.812 | 0.725 | 0.592 | 3.599 | 1.000 (n=100) |
| October relabel, retrieval off | 0.750 | 0.776 | 0.701 | 0.658 | 3.000 | not applicable |
| October relabel plus train-only dense retrieval | 0.805 | 0.812 | 0.709 | 0.700 | 2.896 | 0.994 (n=108) |

The base-plus-dense arm is train-only retrieval. It is not an implementation of the PersonaRAG paper. LightRAG F-REL was not rerun. It remains the measured graph arm in the Model F handoff, and it is not ontology-grounded retrieval.

## New findings

| Arm | Style | Perspective | Task | Completion | Writing | Retrieval grounding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Structured persona prompt, no adapter, retrieval off | 0.892 | 0.828 | 0.731 | 0.267 | 3.514 | not applicable |
| B. Checkpoint 250, retrieval off | 0.568 | 0.634 | 0.708 | 0.133 | 3.219 | not applicable |
| C. Checkpoint 250 plus the same v1 index | 0.694 | 0.714 | 0.675 | 0.458 | 3.182 | 0.996 (n=101) |

Format pass is 1.0 for A, B, and C. Copy pass is 1.0 for A and B and 0.992 for C. Length-cap stops are 91/120 for B, 58/120 for C, and 61/120 for A. Early EOS is 8, 34, and 0. Mean blog length is 529 words for B, 418 for C, and 537 for A. The low completion rate is mostly the frozen 768-token blog and talk budget, not a short early stop.

### Checkpoint 250 versus October relabel, retrieval off

- Style −0.182, median −0.102, CI [−0.246, −0.122]. Closer on blog (−0.086), LinkedIn (−0.224), and X (−0.235).
- Perspective −0.143, CI [−0.268, −0.042].
- Task +0.007, CI [−0.015, +0.030]. No overall task difference. Blog task is higher (+0.042, CI excludes zero) and X task is lower (−0.076, CI excludes zero).
- Completion −0.525, CI [−0.617, −0.433]. Blog −0.733 and talk −0.900. LinkedIn includes zero.
- Format +0.042, CI [+0.008, +0.075]. Both arms are already near the ceiling.
- Writing +0.219 overall, CI [+0.068, +0.378], driven by X (+0.750). Blog writing is lower (−0.411, CI excludes zero).

No single topic moves the overall style mean by more than 0.015.

### Checkpoint 250 plus dense retrieval versus checkpoint 250 alone

Retrieval-off grounding is not applicable, so there is no paired grounding difference. Arm C's claim-support rate is 0.996 on 101 cells where the judge returned claims.

- Style +0.126, CI [+0.084, +0.174]. Farther on blog, LinkedIn, and X.
- Perspective +0.080, CI [+0.001, +0.161]. The interval barely excludes zero.
- Task −0.032, CI [−0.045, −0.020].
- Completion +0.325, CI [+0.225, +0.417]. Still well below the October relabel rate.
- Writing −0.038, CI includes zero.

### Checkpoint 250 plus dense retrieval versus relabel plus dense retrieval

- Grounding +0.002 on 93 paired cells, CI [−0.006, +0.011]. No grounding difference. The same is true inside each format.
- Style −0.112, CI [−0.188, −0.036]. The gain is LinkedIn and X. Blog style CI includes zero.
- Perspective −0.098, CI includes zero.
- Task −0.034, CI [−0.055, −0.013], concentrated in X (−0.095). Blog task CI includes zero.
- Completion −0.242, CI [−0.334, −0.142], concentrated in blog and talk.
- Writing +0.286 overall, again from LinkedIn and X. Blog writing CI includes zero.

### Structured persona prompt versus the unmodified base

- Style −0.151, CI [−0.194, −0.111]. The gain is blog (−0.410) and X (−0.066). LinkedIn CI includes zero.
- Perspective −0.170, CI [−0.281, −0.069].
- Task −0.012, CI includes zero. LinkedIn task is slightly lower.
- Completion −0.108, CI [−0.192, −0.017], concentrated in talk. Blog completion CI includes zero.
- Writing −0.064, CI includes zero. Talk writing is lower.

The structured prompt is closer than the bare base and still much farther than checkpoint 250 (0.892 versus 0.568).

## Limits

The completion gate treats a token-cap stop as incomplete. Checkpoint 250 was trained to write full articles, and this panel keeps the October budgets. A long draft cut at 768 tokens is both a real unfinished ending and a property of the frozen budget. This run did not raise that budget.

The gold topics overlap training families. Do not describe the result as an untouched final test.
