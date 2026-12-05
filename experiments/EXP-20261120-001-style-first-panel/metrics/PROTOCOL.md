# Which metric file is the scored panel

`EVALUATION_CALIBRATION.md` and `metrics/calibration_scores.jsonl` are the panel.py calibration. Direction in that markdown is degraded or model text minus the authentic article. `metrics/style_measurements.json` is the habit measurement that fed `config/frozen_prompts.json`.

`metrics/development_contrasts.json` is the registered generation contrast, from `config/score_executed.py`. `metrics/development_summary.json` is a second contrast from `config/score_panel.py`. The October style means match. The bootstrap intervals differ by the draw. Both gates selected nothing. Quote `development_contrasts.json` for the reported intervals.

`metrics/calibration.json`, `metrics/exemplar_audit.json`, `metrics/reverse_instruction_audit.json`, `metrics/data_identity.json`, `FROZEN_TOPICS.jsonl`, `FROZEN_RULES.json`, and `raw/targets.jsonl` come from a later `config/prepare.py` pass. That pass froze a different eight-plus-eight topic list, used character 3-grams, and wrote `reverse_ready: true` for an alphabetical content-word constructor. Those files are not the prompts that were generated and they are not an authorization to train. The gold-file hash in `data_identity.json` is a hash only. That pass did not generate on the gold file.

`config/generate.py` and `config/score.py` on disk read the prepare.py topic file and expect a `stage` field. The process that wrote `raw/generations.jsonl` had already loaded an earlier generator. It read `FROZEN_PANEL.jsonl`, took the argument `development`, and appended rows with `split` and `id`. A later launch of the on-disk script with argument `dev` exited on `KeyError: stage` and did not truncate the jsonl. Do not rerun `config/generate.py` against this file.
