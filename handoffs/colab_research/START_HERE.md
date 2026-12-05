# Start here

You can run these checks from a clone of the repository. You do not need the author's Windows machine, Ollama, Docker, Airflow, MinIO, or a local Chroma server.

## 1. Get the repository

Clone the private project repository. The GitHub path recorded for the published handoff commit is `andreahcruz/PersonaCloningGen`. Use the branch the author names in the message that accompanies this package. Confirm `AGENTS.md` is at the clone root.

## 2. Get the adapter and the data

The clone includes the tracked files in `DATASETS_AND_SPLITS.md`: raw blogs, cleaned blogs, the 30-topic gold file, the persona profile, and the family split. At packaging time Git did not track checkpoint 250 (including its config and tokenizer), `included_train.jsonl`, `execution_dataset.jsonl`, or `FROZEN_TEST_SAMPLE.jsonl`. `adapter_model.safetensors` is also gitignored.

Ask the author for the folder produced by:

```text
python handoffs/colab_research/scripts/export_checkpoint250.py --destination <upload-folder>
```

Put that folder at the same relative path as the frozen checkpoint, or set `COLAB_ARTIFACT_ROOT` to a directory that contains `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/`.

The author blog files are copyrighted source material already inside the private clone. Do not post them to a public Drive folder.

## 3. Check hashes

From the clone root:

```text
python handoffs/colab_research/scripts/verify_package.py
```

A passing run prints the adapter SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` and the profile `october-2026.v1`. If the weights are absent, the script fails and names the missing file.

## 4. Open Colab

1. Upload the clone, or mount Drive and point Colab at the clone.
2. Runtime: GPU when you generate. CPU is enough for `verify_package.py` and the blocked smoke records.
3. First notebook: `notebooks/00_setup.ipynb`.
4. Install from `requirements-colab.txt`. Leave Colab's existing torch build in place.
5. Set `COLAB_OUTPUT_DIR` to a Drive folder before a long run.

Free-tier GPUs are not guaranteed, and the session can disconnect. The notebooks write under `COLAB_OUTPUT_DIR` when that variable is set.

## 5. Load checkpoint 250

Run `notebooks/01_load_checkpoint250.ipynb`. It copies the adapter and rewrites `base_model_name_or_path` only in the copy. The copy points at `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.

The weight load needs CUDA. A CPU session stops with `UNVERIFIED`. That is the expected workstation result for this package: the GPU load was not executed here.

Checkpoint 250 is the retained benchmark. Methods that test a new adaptation of the original model start from the same base snapshot with no adapter. Use checkpoint 250 as the initial weights only when the question is whether the method improves that adapter.

## 6. First small run

```text
python handoffs/colab_research/scripts/run_method.py --method M-APR
```

This renders the existing English APR prompt on one synthetic sentence and writes a record with null metrics. It does not train.

Then open `notebooks/02_retrieval_eval_smoke.ipynb`. The three-sentence ranker is a wiring check, not a research retriever.

## 7. Run an assigned method

Read `experiments/<method-id>.md`, then open the matching notebook. The notebook calls the same smoke function. A status of `blocked` or `prepared` means the entry point ran and the experiment is not finished.

Do not open `FROZEN_TEST_SAMPLE.jsonl` to choose prompts, retrievers, or checkpoints. Validation titles are the development set. The spent comparison is `EXP-20261121-008`.

## 8. Keep outputs

Set `COLAB_OUTPUT_DIR` to Google Drive. Each method writes `result.json`, `SUMMARY.md`, and `events.jsonl`. Copy a finished run into a new `experiments/EXP-*` directory when it becomes a real measurement. Do not edit frozen experiment folders.

## 9. Read a score

Import scores only through `host_finetune.persona_evaluator`. Smaller October style distance is closer to the reference profile. A model that runs, a lower training loss, or appealing prose is not a result. Null metrics in a smoke file are not scores.

Compare a new arm with checkpoint 250, one-line prompt, retrieval off, unless the paper requires a different control. Say so in `implementation_fidelity`.

## 10. Submit

Commit code under a branch the author approves. Leave adapter weights untracked. Put the result directory in the PR or in the shared Drive folder, including raw JSONL and `result.json`. Use `experiments/EXAMPLE-SYNTHETIC/` as the layout. The example text is synthetic and its metrics are null.

The checklist is in `EXPERIMENT_ASSIGNMENTS.md`.
