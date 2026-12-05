# EXP-20261120-001 style-first panel

Question: on checkpoint 250, with retrieval off, does one isolated prompt change move October style closer than the one-line title prompt by a pre-registered 0.05 margin whose interval excludes zero, without a first-200-word or topic failure?

Held fixed: the checkpoint, the eight development titles, the seeds, the decoding, and the October feature code. One element changed per condition. No factual retrieval. No training.

## What was executed

Development generation wrote 40 unique rows to `raw/generations.jsonl`: eight validation blogs times conditions A, B, C, D, and F. Adapter hash on every row is `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. `retrieval` is false. The registered scoring command is `config/score_executed.py`. It wrote `metrics/development_contrasts.json` and selected nothing. `config/score_panel.py` is a second contrast with the same October means and the same decision. Confirmation was not generated.

The generator command that produced the file was:

`host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261120-001-style-first-panel/config/generate.py development`

The script now stored at that path is a later draft. See `metrics/PROTOCOL.md`.

## Warnings

- n=8 cannot resolve a 0.05 style effect. The gate was written for that fact: a point estimate inside a wide interval is not a win.
- Four condition-A drafts stopped at the 768-token cap. Length is part of the controlled comparison.
- Condition F’s mean is not a uniform shift. Four revisions were copies of A. Two short rewrites dominate the mean.
- `config/prepare.py` ran and overwrote several JSON metric files with a different topic list and a different metric direction. Those files are labeled in `metrics/PROTOCOL.md` and are not the scored result.
- The gold file was hashed by that unused pass and was not a generation input. The untouched blog test was not read as prompt text.
- Condition E was not generated. The selector failed its own check.

## Result

Keep checkpoint 250, retrieval off, and the one-line prompt. No style intervention on this panel earned a confirmation run. The next fine-tune design is written in `REVERSE_INSTRUCTION_SFT_DESIGN.md` and is not launched. The `reverse_ready` flag in the unused prepare.py audit is a different constructor and is not that design’s audit.
