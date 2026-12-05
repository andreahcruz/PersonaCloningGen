# Colab research handoff

This directory is the teammate package for ten literature methods. It does not replace `research_campaign/METHOD_REGISTRY.md`. Canonical method ids are the `M-*` ids in that registry.

Start with `START_HERE.md`. The audit classifications are in `AUDIT.md`.

Checkpoint 250 weights are gitignored. They stay in the experiment directory on a machine that already has them, or in a folder the owner uploads. `scripts/export_checkpoint250.py` copies the inference files without editing the frozen checkpoint.

The 32-topic test in `experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl` is closed. October scoring stays in `host_finetune.persona_evaluator`.
