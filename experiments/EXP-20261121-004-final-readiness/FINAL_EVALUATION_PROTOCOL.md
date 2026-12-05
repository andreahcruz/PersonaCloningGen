# Final evaluation protocol

Do not execute this protocol until a separate authorization says to spend the frozen blog test. This task audited ownership and did not generate or score the test.

## What the test is

File: `experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl`

| Check | Result |
|---|---|
| SHA-256 | `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5` |
| Rows | 32 |
| Strata | 16 `conventional`, 16 `dear_saastr` |
| Split field | `test` on every row |
| Unique `group_id` | 32 |
| Overlap with the 4,000 executed training visits | 0 |
| Overlap with `FROZEN_VALIDATION_SAMPLE.jsonl` (32 rows) | 0 |
| `raw/test_generations.jsonl` | absent |
| Bodies read by the audit | no |
| Titles printed by the audit | no |

`FINAL_HELDOUT_TEST.md` in that experiment says no validation checkpoint met the selection rule, the test prompts were not generated, and they were not used to pick a checkpoint. `EXP-20261117-006` must not be an arm: it trained on historical validation and test blogs.

The audit script is `config/audit_frozen_test.py`. It counts strata and group overlap. It does not print titles or bodies.

## Predeclared comparison

Selected model: checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

The existing generator accepts adapter directories only. `FastLanguageModel.from_pretrained` is called on each `name=folder` argument, and the folder must contain `adapter_model.safetensors`. A base-model arm is not a supported argument. The base-model comparison that already exists is the retrieval-off panel in `EXP-20261119-001`. Putting the base model on these 32 prompts would require an evaluator change, which this protocol does not authorize.

Arms that must not be added after anyone sees a test draft: blog-only step 215, three-epoch step 429, the retrieval-conditioned arms, the reverse-instruction arms, StyleVector, and the `EXP-20261117-006` all-blog adapter.

Prompt: each row already stores `instruction`. The inspected prefix is the one-line blog prompt. The audit did not print titles. Persona, format specification, dense retrieval, and LightRAG are not arguments of this generator.

Decoding stored on every test row, and used by `budget_pilot.complete` through `compare_adapters.py`: temperature 0.7, top-p 0.9, repetition penalty 1.15. Every row’s `max_new_tokens` is 2008, and every row has its own seed. That 2008 cap is the budget frozen into the test file. It is not the October 768 benchmark, and this protocol does not rewrite the file to 768.

Evaluators, unchanged: `generate_suite.py` and `score_suite.py` in `experiments/EXP-20261118-001-controlled-blog-sft/config/`. Reference profiles are the validation-blog profiles those scripts already build. No new metric and no threshold change.

The selection rule in that experiment’s `TRAINING_PLAN.md` already fired on the validation sample: no candidate cleared it, so checkpoint 250 stays. The test reports that selected model. It is not a new selection pass.

## Exact command, not to be run in this task

From the repository root, with the training interpreter:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261118-001-controlled-blog-sft/config/generate_suite.py test checkpoint_250=experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250
```

Then, only after that file exists and has 32 `checkpoint_250` drafts:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py test
```

`generate_suite.py` reads `FROZEN_TEST_SAMPLE.jsonl` and writes `raw/test_generations.jsonl` inside the frozen experiment. `score_suite.py` scores those drafts and also loads cleaned blog bodies for the 32 test rows and for the validation references. Running either command consumes the test. With only the checkpoint-250 arm present, the scorer still writes absolute style and perspective means and leaves `paired_minus_checkpoint_250` empty. That is the table this unchanged script can produce.

## Required tables

- Absolute checkpoint-250 means for style, perspective, sentence-final count, citation-artifact count, and source-copy count, as `score_suite.py` already writes them.
- Paired differences only if a second adapter arm was named before generation started. The unchanged scorer has no base-model arm.
- Completion: drafts written, stop reason, and any prompt id that failed.
- A one-row statement that the test was not used to choose the adapter.

## Failure and partial completion

- If generation stops early, leave `raw/test_generations.jsonl` as the partial file and do not delete completed rows. The script’s existing resume set is `(arm, prompt_id)`.
- Do not fill a missing draft with an Ollama sample or with an October-budget demo sample.
- Do not score a partial file as the final table. Record the missing ids.
- If the GPU run is interrupted, resume the same command. Do not change temperature, seed, or the cap between the first and second pass.
