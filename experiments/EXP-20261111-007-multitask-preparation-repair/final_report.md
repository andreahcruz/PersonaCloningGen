# EXP-20261111-007 — readiness report

**Dataset preparation PASS. The bounded 250-step training run is NOT_READY.** No model was loaded. No optimizer step, generation, or judge call ran. EXP-20261111-006 files were hashed before and after this run and did not change.

## Root cause

EXP-006 failed authorship because `blog:17` is an explicit collaboration and still entered the candidate. Its derived-task builder accepted only sentence-final double newlines, so cleaned single-newline blogs produced 7 openings and 7 continuations. A 250-step plan would have repeated those rows more than 85 times. This repair keeps that evidence and rebuilds the candidate in this directory.

## Authorship

Length-eligible records: 24,235.

| Class | Records | Training use |
| --- | ---: | --- |
| Ordinary source record, no byline | 3,378 | Eligible under the user-attested blog policy. 2,728 admitted. 650 remain out for another gate. |
| Confirmed target author | 13,439 | Eligible when every other gate passes. |
| Target author mentioning another person | 7,269 | Eligible when every other gate passes. Mentioning a person is not treated as collaboration. |
| Confirmed third party | 69 | Excluded. |
| Collaborative or mixed | 26 | Excluded. Includes `blog:17`. |
| Uncertain | 54 | Withheld. 52 unattributed recap or interview leads, 1 guest marker in the title or opening, 1 transcript heading. |

Blogs excluded only because a byline is missing: **0**. Uncertain rows are not admitted. Forty-nine of the uncertain rows are in the review file; five also hit another exclusion. These regex decisions are not an authorship certificate.

## Before and after

EXP-006's rejected candidate had 9,161 train, 1,467 validation, and 1,435 test documents, with 7 openings and 7 continuations.

This candidate admits 10,841 train, 1,804 validation, and 1,789 test documents (14,434 total; 9,889 train families). Training blogs are 1,642, LinkedIn 458, and X 8,741. Derived training rows are 1,622 openings and 1,620 continuations. Twenty admitted training blogs had no natural boundary pair. Two continuations were dropped because the prompt overlapped the target, which is why the continuation count is two lower. One withheld review blog also had no boundary pair.

Of the 12,172 EXP-006 exclusions:

- A, confirmed invalid: 80.
- B, retained to protect unresolved ownership or a cross-split duplicate: 6,393.
- C, old primary rule is not a sufficient reason: 2,948. Of those, 2,384 now pass admission. The other 564 are old speaker-marker false positives that another gate still excludes.
- D, still needs review or another retained gate: 2,751. This includes 2,238 possibly incomplete sources.

Deterministic ownership recovery resolved 412 length-eligible documents, all by a same-medium normalized full-text hash with one historical owner. 5,570 remain unresolved. 5,446 of those unresolved rows are historical `dropped_x_cap` drops. They were not given a new split.

## Exposure and loss

The mixture is unchanged: 40% complete articles, 25% short posts, 20% openings, 15% continuations, and 30/70 LinkedIn/X inside short posts. At 250 steps and 16 examples, planned visits are 1,600, 1,000, 800, and 600. Each pool's per-example visit cap is 1. The seed-298 plan touches 2,630 documents. The maximum document exposure is 3, from a blog that also supplies an opening and a continuation. That replaces the rejected plan's maximum of 203.

Expected supervised-token shares are 68.8% complete articles, 19.9% continuations, 7.7% openings, 2.5% LinkedIn, and 1.1% X. The installed `ForCausalLMLoss` path divides the window by the count of supervised tokens, so those token shares, not the example weights, are the gradient shares. Weights were not changed to hide that fact.

## Validation and storage

Admitted validation chat length maxes at 1,552 tokens. Test maxes at 1,524. Train contains 289 documents over 2,048 tokens, up to 13,494. The frozen validation proposal uses validation owners only: 8 short and 8 medium. There is no long band to draw. Train documents were not borrowed. A long-document check needs a separately approved held-out collection.

The rank-16 adapter arithmetic from the pinned config is 41,943,040 trainable parameters, 80 MiB in BF16, plus an 80 MiB lower bound for two 8-bit Adam moments. Four copies, three recovery checkpoints plus a best checkpoint, are a 640 MiB lower bound. Block scales were not measured from a saved file. Free disk is about 11.8 GiB, so the lower bound fits. This is not a measured checkpoint write.

Available RAM at the audit was 9.506 GiB. The training startup gate remains 16 GiB.

## Tests

12 CPU tests passed, covering the byline policy, collaboration and third-party fixtures, single-newline boundaries, abbreviation and decimal cuts, token-weighted loss, unchanged EXP-006 and source hashes, withheld uncertainty, exact spans, one split per family, the validation proposal, and installed response masks on 12 length and task representatives. `blog:17` is collaborative and is not admitted.

## Recommendation

Do not start the 250-step run. CPU preparation is repaired and auditable, and two blockers remain: startup RAM below 16 GiB, and no long held-out validation documents. The 54 uncertain records stay out until a person reviews them. Do not move training families into validation, and do not change the mixture to compensate for token-weighted loss.
