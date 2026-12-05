# Ledger

- updated: 2026-12-02
- stage: finished under DEC-044

## Completed

- Step 40 was scored and not used as the start. It remains at raw/continuation/step_0040.
- Eligible train pool: 1,601 blogs, 8,345 X posts, 446 LinkedIn posts.
- Coverage pass: 14,525 unique rows, 3,490,389 supervised tokens, 3,632 steps, 8,005 seconds of step time. Checkpoints at steps 363, 908, 1816, 2724, and 3632.
- DPO: 579 pairs from coverage step 3632. Checkpoint raw/dpo/step_0579.
- Architecture screen on the DPO weights. The full stack fit and was worse.

## Current

- Nothing is training. Pass 2 stays operational. The new checkpoints are not installed.

## Resume

Do not resume training unless a new task says so. The coverage command continues from raw/coverage/resume if that file is behind the log:

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261202-001-writing-convergence/config/train_coverage.py train
```

That command is already complete.
