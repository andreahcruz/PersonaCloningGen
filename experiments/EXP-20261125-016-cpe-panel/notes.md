# EXP-20261125-016-cpe-panel

WAVE-C-23 is still generating the 24-title Critique-Post-Edit panel. This manifest registers that run. It is not a finished result.

`config/generate.py` reuses the four development titles already written by EXP-20261125-011 and continues the missing arm/title cells. At registration, `raw/generations.jsonl` had 25 rows: checkpoint 250 had 13, and hybrid, PPO, and refresh had 4 each. `config/score.py` stops unless it finds 96 drafts. No metrics file exists.

Gold evaluation does not apply. The prompts are the frozen development p0 titles. Retrieval is off. The random seed is the seed stored on each topic row. Package versions match the completed sibling runs on this machine; this manifest does not record a new environment probe.
