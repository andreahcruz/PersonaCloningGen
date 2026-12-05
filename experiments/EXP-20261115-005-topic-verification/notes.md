# Notes

Question: can a second pass reject bad topics before they become training pairs?

Held fixed: checkpoint 250, the split, October 2026 evaluation, author text, and the decision not to bulk-label unless the fresh audit cleared 95% precision with no stance reversals.

The verifier prompt was edited once on ten already labeled pairs, then frozen. `FRESH_VERIFIED.jsonl` was not used to edit it. The same model generated and checked the topics. The audit is separate from that model.

Warning: observed precision was 92% (95 of 103). Events, a job pitch, and link titles were accepted. No social training file was written.

Classifier change from v1: the phrase "open role" alone is not a job ad. Documented in `SEMANTIC_FAILURE_ANALYSIS.md`.
