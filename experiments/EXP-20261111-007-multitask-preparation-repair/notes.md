# EXP-20261111-007 — CPU multitask preparation repair

Question: can the EXP-20261111-006 dataset defects be repaired on CPU without changing historical splits, the provisional task mixture, or EXP-006 evidence?

Held fixed: cleaned sources, EXP-20261001-008 split assignments, gold-family and prior quarantine exclusions, canonical-chat.v1, the 40/25/20/15 mixture, and the 30/70 LinkedIn/X short-post split. No model weights were loaded. No training, generation, or judging ran.

## Root cause carried forward from EXP-006

The rejected candidate kept an explicit collaboration (`blog:17`) and built openings only at sentence-final double newlines, yielding 7 pairs. Cleaned blogs mostly use single newlines. That was a builder failure, not evidence that the corpus has only 7 boundaries.

## What this run changed

Authorship is contextual. Known collaboration and explicit third-party bylines are excluded. Uncertain records are withheld. Ordinary cleaned blogs without a byline stay eligible under the existing user-attested blog policy and are labeled `ordinary_source_record`. A missing byline is counted, not treated as an exclusion. This is not authorship certification.

Derived openings and continuations use sentence-final boundaries, including single newlines, and keep exact source spans. One opening and one continuation are taken per eligible training blog. No extra overlapping cuts were added.

Ownership is recovered only when one historical owner is reproduced by a same-medium normalized text hash or by a provenance identity that also matches the authoritative split row. Unresolved rows stay unresolved. Validation and test families were not moved into training.

## Verdict

Dataset preparation passes the CPU checks. The 250-step training run is **not ready**. Available RAM is 9.506 GiB, below the 16 GiB startup gate. Admitted validation and test documents still top out at 1,552 and 1,524 chat tokens, so long-document validation cannot be built from held-out owners. The installed loss normalizes by supervised tokens, so the example mixture does not equal gradient share.

## Failures and warnings

- Training startup RAM fails.
- No admitted validation document exceeds 2,048 chat tokens.
- 54 length-eligible records remain uncertain and are not training data.
- 5,570 length-eligible records still have unresolved ownership. 5,446 of those carry the historical `dropped_x_cap` balance reason.
- Near-duplicate screening can miss paraphrases.
- Regex attribution and user attestation do not certify authorship.
