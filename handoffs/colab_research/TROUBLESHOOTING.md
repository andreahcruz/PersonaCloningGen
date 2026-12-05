# Troubleshooting

## verify_package.py cannot find the adapter

`adapter_model.safetensors` is gitignored. Copy the export folder onto the checkpoint path, or set `COLAB_ARTIFACT_ROOT`. A hash mismatch means the file is not checkpoint 250. Do not continue with a different adapter under that name.

## The adapter config points at a Windows path

That is the frozen file. Load through `shared.generation.prepare_portable_adapter`. Do not edit the file under `experiments/EXP-20261111-010-multitask-training/`.

## CUDA is false

The loader raises, and the notebook prints `UNVERIFIED`. Switch the Colab runtime to GPU and run the cell again. A CPU pass of `verify_package.py` does not become a GPU pass.

## Out of memory

Lower `max_new_tokens` and keep the sequence window at 4,096. A free-tier session may still fail a long blog. Record the failure in `result.json`. Do not switch to a smaller base model and keep the checkpoint-250 label.

## A notebook cannot import shared

The clone root must contain `AGENTS.md`. The notebook walks parents from the current directory. If Colab opened a single notebook without the repo, upload the repo or mount the Drive clone and `cd` there.

## PersonaRAG, LightRAG, and dense retrieval look interchangeable

They are three systems. Read `METHOD_FIDELITY.md` before naming a result.

## The smoke status is blocked

That is a completed entry-point check, not a completed experiment. The method page lists the missing asset. Do not fill the gap with a substitute and keep the paper's name.

## Drive disconnect

Outputs live only in `COLAB_OUTPUT_DIR` if that variable was set. The `results/local` folder inside the clone disappears with the Colab disk.

## Secrets scan

`verify_package.py` fails if a code, notebook, or config file contains `hf_`, `ghp_`, `github_pat_`, `AKIA`, `BEGIN PRIVATE KEY`, or `AIza`. Keep tokens out of the package.
