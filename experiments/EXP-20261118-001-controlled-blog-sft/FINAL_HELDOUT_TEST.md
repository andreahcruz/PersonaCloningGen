# Final held-out test

The test sample was frozen before training: 16 Dear SaaStr and 16 conventional titles, in families that are absent from the training visits and from the validation prompts. The file is `FROZEN_TEST_SAMPLE.jsonl`.

No validation checkpoint met the predeclared selection rule, so no new candidate was sent to the test. The test prompts were not generated and were not used to pick a checkpoint. Spending them after a failed validation screen would turn the test into another model-selection pass.

Checkpoint 250 remains the comparison baseline. The EXP-20261117-006 all-blog adapter was not scored here, because that adapter trained on historical validation and test blogs.
