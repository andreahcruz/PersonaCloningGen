# Handoff

`EXP-20261123-007` trained three adapters on the Transformers and PEFT path. Unsloth was not used. Checkpoint 250 was not loaded.

The corpus has 126 imperfect neutral statements from 32 train documents. Six still contain rhetorical wording. Diagnostic, plain style, and deflated style each ran 30 steps. All 96 modules yielded a learned basis. Hashes are in `RESULTS.md`.

On four development titles and 96 new tokens, October style moved from 2.773 on the base arm to 1.131 with the plain style adapter and 1.085 with the deflated style adapter. Perspective was 0.828, 0.925, and 0.763. Deflation alone left style at 2.708 and moved perspective to 1.035. The outputs are short and often framed as drafts. This is not a promotion.

DPO, TinyStyler fine-tuning, RAFT, AuthorMix, ASTRAPOP, and critique-post-edit were not trained in this run.
