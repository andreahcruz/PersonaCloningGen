# Project state audit

Date: 2026-11-21. Branch `codex/ft-mtask-01`, commit `2793adef040fa4461931ecd5c5ceb32bf390fc6e`, worktree dirty. This audit reads the current files. It does not train, promote an adapter, or open the unused blog test.

## What is selected

Checkpoint 250 stays the selected research adapter.

- Directory: `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`
- `adapter_model.safetensors` SHA-256: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`
- Base snapshot: `models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`
- Inference code: `host_finetune/checkpoint250_pipeline.py`, dispatched by `host_finetune/demo_backend.py`

Later measured adapters were not promoted. The reasons are in `RESEARCH_RESULTS_MASTER_SUMMARY.md`.

## Implementation checklist

| Area | State on 2026-11-21 | Evidence |
|---|---|---|
| 1. Model and inference | Ready for local generation. October 768 is the default. Production 2008 is explicit. | EXP-20261121-003 production smoke; this experiment's API and Streamlit AppTest |
| 2. Application | Streamlit script generates a full October blog. The graphical browser opened the page and showed the defaults. A browser click did not commit the topic. FastAPI answers `POST /generate` when FastAPI is on `PYTHONPATH` and is not installed in the training venv. | `APPLICATION_ACCEPTANCE_TEST.md`, `API_ACCEPTANCE_TEST.md` |
| 3. Optional retrieval | Dense `lemkin_train_only` count reconfirmed at 21,193 and stays off by default. LightRAG `storage_expand_v1` remains the partial graph from EXP-20261121-003. The 3-document store is not the corpus. | `OPTIONAL_COMPONENT_STATUS.md` |
| 4. Evaluation and reproducibility | Frozen 16+16 test file hash checked. Group overlap with executed visits and the validation sample is 0. `raw/test_generations.jsonl` does not exist. The test was not generated. | `metrics/frozen_test_audit.json`, `FINAL_EVALUATION_PROTOCOL.md` |
| 5. Research documentation | Completed, invalid, blocked, and unimplemented methods are separated in the master summary. Numbers are copied from the named experiment files. | `RESEARCH_RESULTS_MASTER_SUMMARY.md` |
| 6. Demonstration and presentation | Runbook and outlines are written. No new slide file and no overwrite of the first-semester report. | `DEMONSTRATION_RUNBOOK.md`, `FINAL_REPORT_OUTLINE.md`, `PRESENTATION_OUTLINE.md` |

## Rubric sources that exist

`docs/final_report_support/10_rubric_compliance_matrix.md` paraphrases the task statement and records Demo 2 points (modeling 3, evaluation 3, web/UI 4, presentation 2.5) plus workbook 4.1–4.5, 5.1–5.4, 6.1–6.4, and appendices A–C. It says the matrix does not award a grade. PDF paths it names were not re-read in this session: `reports/Workbook #1 Rubric.pdf`, `docs/research/derived/workbook1rubric(1).pdf`, `reports/Project Demo slides rubric.pdf`.

`docs/rubric_matrix.md` is an older planning baseline. It is historical evidence of prior work, not a new grade.

The highest gap that matrix already records is the 4-point web demo (no LightRAG route, no screenshots, no video) and 6.3 / Appendix A (no GUI screenshots, no runtime target). This experiment adds a local Streamlit and API check. It does not close the video, screenshot, or runtime-target gap.

## What was not changed

Historical `experiments/EXP-*` outputs, raw source data, model weights, and the LightRAG snapshot were not edited. Evaluators were not edited. The 30-topic gold file and the 16+16 blog test were not used as generation prompts.
