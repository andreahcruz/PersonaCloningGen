# Selected model manifest

This file freezes the configuration that the application and the research comparisons use. It does not copy weights and it does not change a historical checkpoint.

## Identity

| Item | Value |
|---|---|
| Adapter directory | `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250` |
| Adapter SHA-256 | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |
| Base model | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` |
| Base snapshot | `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` under the local Hugging Face hub cache |
| Tokenizer | snapshot tokenizer, class `PreTrainedTokenizer`, `model_max_length` 131072. Unsloth loads it as a legacy tokenizer. |
| LoRA | r=16, alpha=32, dropout 0, target modules `up_proj`, `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `down_proj`, PEFT 0.19.1, task `CAUSAL_LM`, `use_dora` false, `use_rslora` false |
| Quantization | 4-bit load at inference through Unsloth. The adapter file is not a merged 16-bit model. |
| Inference stack | training venv Python 3.11.9, torch 2.10.0+cu128, unsloth 2026.5.2, transformers 5.5.0. xformers 0.0.35 is present. Flash Attention 2 did not load in EXP-20261121-003. |
| Hardware used for the recorded smokes | NVIDIA GeForce RTX 5070 Ti, 16303 MiB. Peak `nvidia-smi` used memory in the EXP-20261121-003 blog smoke was 8598 MiB. |

## Prompt and decoding

Blog prompt: `Write a blog post in the style of Jason Lemkin about: {topic}`

LinkedIn prompt: `Write a LinkedIn post in the style of Jason Lemkin about: {topic}`

X prompt: `Write an X post in the style of Jason Lemkin about: {topic}`

Shared decoding: temperature 0.7, top-p 0.9, repetition penalty 1.15. Persona block off. Format specification off. Retrieval off.

| Preset | Blog | LinkedIn | X | How it is selected |
|---|---:|---:|---:|---|
| October | 768 | 320 | 160 | Default. This is the benchmark budget. |
| Production | 2008 | 551 | 160 | Only when the caller sets `budget=production`. |

Inference window 4096. Overflow refuses. Both `max_new_tokens` and `max_length` are passed; Transformers warns, and `max_new_tokens` takes precedence. That warning was observed again in the AppTest log. It was not patched.

## Retrieval defaults

- Dense: off. Collection, when named, is `lemkin_train_only` (21,193 entries on 2026-11-21).
- LightRAG: off. The partial store, when named, is `artifacts/lightrag/model_f/storage_expand_v1`.
- The two paths are not combined.

## Evaluation and data identities

- Evaluator scripts, unchanged: `experiments/EXP-20261118-001-controlled-blog-sft/config/generate_suite.py` and `score_suite.py`.
- Frozen validation sample and frozen test sample live in that experiment. Test SHA-256 `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5`, 32 rows, 16 conventional and 16 Dear SaaStr.
- Split assignment file: `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl`, SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`.
- 30-topic comparison file, which is not the untouched final test: `data/openai_ft/lemkin_gold_eval.jsonl`, SHA-256 `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`.
- Reference profiles used by the existing October scorer stay the files that scorer already loads. This task did not add a metric or a threshold.

## Verify without modifying the adapter

1. Hash `adapter_model.safetensors` and compare it with the value above.
2. Read `adapter_config.json` and confirm the base snapshot id.
3. Call `host_finetune.checkpoint250_pipeline` or `POST /generate` with the default budget and confirm `is_checkpoint_250` is true only when that hash is returned.
4. Do not write into the adapter directory. Do not run `generate_suite.py` on the test split as part of this check.
