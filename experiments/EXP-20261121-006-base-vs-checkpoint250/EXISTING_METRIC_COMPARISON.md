# Existing metric comparison

These four prompts are not rows of the October panel. `score_suite.py` was not edited and was not run on the frozen validation or test files. The numbers below are the existing functions applied to these drafts:

- `style_distance` and `reference_profile` from `host_finetune/voice_distance.py`
- `fixed_length_distance` from `eval_tools/voice_fixed.py`, first 200 words
- `topic_coverage`, `repetition`, and `citation_flags` from the October `score_suite.py`
- `sentence_final` from `host_finetune/relabel_continuations.py`

The reference profiles use validation blogs the same way `score_suite.main` does, excluding the frozen validation prompt ids. Dear SaaStr uses 162 reference posts. Conventional uses 483. Test bodies were not read. Lower style and perspective distance is closer to that reference. One draft per cell is not a confidence interval and is not a reason to change the selected model.

| Draft | Arm | Tokens | Stop | Sentence-final | Style | Fixed-200 style | Perspective | Topic coverage | Repetition |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| RevOps | Base | 507 | eos | yes | 1.572 | 1.419 | 0.527 | 0.556 | 0 |
| RevOps | Checkpoint 250 | 1,208 | eos | yes | 0.646 | 1.156 | 0.170 | 0.667 | 0 |
| Usage pricing | Base | 572 | eos | no | 2.155 | 1.431 | 0.810 | 1.000 | 0 |
| Usage pricing | Checkpoint 250 | 947 | eos | yes | 0.695 | 0.809 | 0.480 | 0.667 | 0 |
| Procurement | Base | 569 | eos | yes | 1.477 | 1.574 | 0.956 | 0.800 | 0 |
| Procurement | Checkpoint 250 | 1,471 | eos | yes | 0.471 | 0.688 | 0.317 | 0.700 | 0 |
| Second product | Base | 500 | eos | yes | 1.585 | 1.559 | 1.598 | 0.333 | 0 |
| Second product | Checkpoint 250 | 627 | eos | no | 0.713 | 0.912 | 0.847 | 0.444 | 0 |

On all four drafts, full-draft style, fixed-200 style, and perspective distance are lower for checkpoint 250. Topic coverage is higher for the base model on usage pricing (1.000 versus 0.667) and procurement (0.800 versus 0.700). Repetition, as the existing 8-token repeat rate, is 0 for every draft. `t.co`, `pic.twitter.com`, and `http` counts are 0 for every draft. Source-article 8-gram overlap is not defined here, because these prompts are not source articles.
