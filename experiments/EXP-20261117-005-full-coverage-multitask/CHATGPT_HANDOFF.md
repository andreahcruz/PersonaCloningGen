# Handoff

Checkpoint 250 stays `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Do not promote the full-coverage adapter.

`experiments/EXP-20261117-005-full-coverage-multitask` trained one fresh rank-16 adapter, `6d74366c3f694fe0612277bb32f9af74e7aa46892043ee763684be030c9e461f`, for 338 steps. The file added 1,319 new social posts beside the checkpoint-250 visit order. Host RAM stopped the run several times. Restarts continued from the saved optimizer state. The last segment reached step 338. Validation loss on 16 blogs was 2.68.

October 2026, retrieval off: style +0.245 [+0.188, +0.305] versus checkpoint 250, perspective +0.246 [+0.117, +0.389]. LinkedIn and X account for most of the style loss. Completion is higher. Writing quality is lower. Copy and format are unchanged. Development ceilings do not reverse that. LinkedIn and X drafts get short and farther from the author.

No second training run.
