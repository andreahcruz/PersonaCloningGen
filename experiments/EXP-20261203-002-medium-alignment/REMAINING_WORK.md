# Remaining work

The three authorized SFT runs are finished. No GPU job is running. No adapter is installed.

Recorded:

- X-only, 8,640 rows, 2,160 steps, checkpoints under `raw/x/`.
- Context-free and context-aware, the same 2,541 rows and 636 steps each. Checkpoints under `raw/context-free/` and `raw/context-aware/`.
- 381 development generations in `raw/development_generations.jsonl`.
- `SPECIALIST_COMPARISON_RESULTS.csv`, `MATCHED_CONTEXT_ALIGNMENT_RESULTS.csv`, and `GROUNDED_ARCHITECTURE_RESULTS.csv`.

Not launched, and not justified by these results:

- LinkedIn-only and social-only training.
- A DPO pass.
- Individual context-component ablations.
- A required-fact SFT curriculum. The current context-aware adapter was not trained on required facts, and it scored 0/16 when the amount was only in the fact contract. That curriculum would be a new experiment, not a continuation of these checkpoints.

Do not install. Do not open the 346-URL reserve. Do not edit EXP-20261203-001. Do not call `train_coverage.py`.
