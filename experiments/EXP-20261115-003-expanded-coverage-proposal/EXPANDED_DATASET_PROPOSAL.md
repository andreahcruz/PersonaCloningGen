# Expanded dataset proposal

This is a proposal. No training file was frozen, and no fine-tune was started. Checkpoint 250 stays selected.

## Tasks

The primary tasks are complete blogs, complete LinkedIn posts, and complete X posts. The instruction is one topic line:

`Write a complete {blog post|LinkedIn post|X post} in the style of Jason Lemkin about: {topic}.`

Blog topics are the titles. Social topics come only from an accepted label. Angles, persona profiles, format profiles, and retrieval stay out of the training instruction. Author text, the authentic ending, and the assistant end-of-turn token stay as they are. Openings and continuations stay out; the reason they might be tested later is in `TRAINING_EXPOSURE_OPTIONS.md`.

## What can be added without a new split

| Pool | Documents | Supervised tokens | Status |
| --- | ---: | ---: | --- |
| Admitted train blogs not in Design A, excluding two session roundups | 10 | 13,498 | Ready |
| Other admitted train blogs already used by Design A | 1,630 | 2,081,573 | Already trained once |
| Unused admitted train LinkedIn | 158 | 37,246 | Train-owned, needs an accepted topic |
| Unused admitted train X | 8,047 | 368,630 | Train-owned, needs an accepted topic |
| Validation and test, all formats | 3,593 | not for training | Held out |
| Below-floor social posts | 5,514 | not official | No official family |

Source families for the ready rows are the families already on the admitted train ledger. No evaluation family is moved.

## What should not be repeated

Do not build another 164-step file that is the same 1,630 articles plus a small social sample. Do not repeat articles to reach a round step count when unused unique documents exist. Do not train the 8,047 X posts on the generic fallback topic. That would raise unique-document count and would not test topic-conditioned supervision.

## Selection if a later run happens

Keep `october-2026.v1`, its judge prompts, the historical rows, and the gold file unchanged. Style and perspective remain the selection metrics. Task adherence, calibrated writing quality, completion, copying, and format compliance remain guardrails. Keep the fixed-length style diagnostic. Do not add a new style metric or a composite score, and do not train against the frozen panel scores.

The pre-registered rule from Design A still applies until a new rule is written before the next scores: style must move closer with an interval that excludes zero, and an interval that contains zero is not a match. Perspective may not move farther by an interval that excludes zero. This document does not start that run.

## Resource gate for any later launch

Repeat the Design A preflight. Context stays 16,384. The longest admitted article is already in the set that peaked at 11,281 MiB. Require at least 8 GiB free host RAM at launch, a GPU that is not already holding another model, and enough disk for four checkpoints of about 190 MB. The last run's RAM floor was 181 MiB. Treat another drop to that level as a stop, not as a reason to change the data.
