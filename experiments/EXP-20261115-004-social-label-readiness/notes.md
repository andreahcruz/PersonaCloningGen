# Notes

Question: can a topic-only labeler produce reliable X and LinkedIn training pairs from admitted train posts without another fine-tune?

Held fixed: checkpoint 250, the official split, October 2026 evaluation, author-written targets, and the decision not to bulk-label unless a fresh sample passed.

The prompt was revised once on the regression ids. Mechanical gates were reapplied to those model outputs. `FRESH_V4_LABELS.jsonl` was written after `config/validation_protocol.json` and was not used to edit the code.

Warning: bulk labeling is not authorized. The fresh sample has stance and answer-leak failures. The job-ad rule false-rejects advice that says "open role." No training file was frozen.

The census group ids and class counts are in `metrics/`. `raw/fresh_preview.txt` is the audit sheet and is not a training set.
