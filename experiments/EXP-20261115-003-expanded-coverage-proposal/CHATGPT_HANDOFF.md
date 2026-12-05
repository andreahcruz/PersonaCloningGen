# Handoff

Checkpoint 250 stays the selected adapter: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training run was started. `october-2026.v1` was not changed.

Directory: `experiments/EXP-20261115-003-expanded-coverage-proposal`.

- Cleaned floors still match the prior census: 3,466 blogs, 809 LinkedIn posts, 19,960 X posts. Admitted train is 1,642 / 458 / 8,741. Validation and test stay out.
- Only 12 admitted train blogs were absent from Design A. Two are session roundups. Ten ordinary articles, 13,498 supervised tokens, are the ready blog addition.
- The unused mass is 8,047 train-owned X posts and 158 train-owned LinkedIn posts, 405,876 supervised tokens. They need accepted topics before they belong in a topic-conditioned file.
- Below-floor posts: 4,317 X and 1,197 LinkedIn. Style accept is 3,804. None has an official split. A proposed 80/10/10 assignment is on the flag file and is not adopted.
- Label v3 drops angles. On a fresh 100-post sample it still labeled a SaaStr event schedule. Do not bulk-label.

The next dataset, when it is built, is complete documents only, topic-only instructions, and no repeated articles. It is not ready to train. Do not start Design B, a preference run, or a demo change from this audit.
