# Colab setup

## Runtime

Use a GPU runtime for generation. CPU is enough for hash checks, contract tests, and the smoke records. Free Colab can disconnect, can deny a GPU, and can change the GPU type between sessions. Save after each arm.

## Install

In the notebook, from the clone root:

```text
pip install -r handoffs/colab_research/requirements-colab.txt
```

Do not pip-install a different torch over the Colab build. `peft==0.19.1` matches the adapter file. Unsloth is not required for `shared/generation.py`.

## Environment variables

| Variable | Purpose |
|---|---|
| `COLAB_ARTIFACT_ROOT` | Directory that mirrors repository-relative artifact paths, including the adapter weights. |
| `COLAB_OUTPUT_DIR` | Persistent directory, usually under Google Drive. |
| `HF_HOME` | Optional Hugging Face cache on Drive so the base model survives a restart. |

Do not put a Hugging Face token in a notebook. If the base model is public, Colab can download revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` without a token. If a later gate requires a token, the teammate uses Colab's secret UI and an environment variable that is not saved into the repository.

## What this environment replaces

| Workstation piece | Colab replacement |
|---|---|
| Unsloth local snapshot path | Hugging Face id plus revision, in an adapter copy |
| Ollama | Not used. Generation goes through Transformers. |
| Chroma server | A local index built inside the session, only for a method that declares retrieval |
| LightRAG plus Ollama | An exported graph plus a declared Hugging Face embedder, after the export exists |
| MinIO, Docker, Airflow | Not used |

## Memory

Checkpoint 250 is a 4-bit 8B adapter. A T4-class GPU is the intended free-tier target and was not verified here. Context for the Colab smoke is 4,096 tokens. The training window was 16,384 tokens. Do not assume a free session can train at 16,384.

Set `COLAB_OUTPUT_DIR` before the first generation. The smoke writers create the directory.
