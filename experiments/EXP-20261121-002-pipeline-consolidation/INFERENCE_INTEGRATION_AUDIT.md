# Inference integration audit

The demo command `generate.py` still calls Ollama. Its registered models include `llama3.1` and `lemkin-relabel`. Those are GGUF models. They are not the checkpoint-250 QLoRA adapter.

The adapter that was trained to global step 250 is `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`. Its `adapter_model.safetensors` sha256 is `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The new entry point refuses an Ollama model name or a GGUF path.

`host_finetune/checkpoint250_pipeline.py` is the generation entry point. `generate.py` was not edited and was not switched over. Nothing was deployed.

## What was executed

| Check | Result |
|---|---|
| Adapter hash | Matches `11af8df6…` before and after the loads |
| Default prompt | `Write a blog post in the style of Jason Lemkin about: making the first sales hire` |
| Chat template | 53 tokens, retrieval off |
| Decoding | temperature 0.7, top-p 0.9, repetition penalty 1.15 |
| Two samples, seed 250, 16 new tokens | Same token ids. Stop reason `length` because the cap was 16 |
| Persona plus LinkedIn format spec, no retrieval | 400 prompt tokens. Both blocks present. Labeled unvalidated |
| Dense index | `lemkin_train_only`, 21,193 documents. One query returned 3 hits. No draft |
| Dense plus adapter | 2 excerpts, 213 prompt tokens, 8 new tokens, persona absent |
| Unit tests | 9 passed |

The generation window is 4,096. Training used 16,384. A prompt that does not leave room for the output budget is refused. Context is not truncated to make it fit.

`rag_active.json` currently selects the v2 shadow collection. The dense option does not follow that pointer. It uses v1, which is the index the October dense arm used.

## LightRAG

The library default directory `artifacts/lightrag/model_f/storage` has a catalog of 3 documents. That store is not F-SOURCE and is not usable as optional context.

`artifacts/lightrag/model_f/storage_expand_v1` has 2,871 catalog rows. Its catalog file is the same size as the query catalog copied into `EXP-20261103-001-model-f-source-unified-panel`. A live LightRAG query was not run, so this path is available on disk and untested with checkpoint 250. The pipeline will not attach it unless `--lightrag` is set, and the command-line entry point does not launch that query by itself.

## Formats

Blog, one-line, retrieval off, is the October selection prompt. LinkedIn and X use the same one-line pattern and are labeled as scored formats whose completion and length were not solved. The YAML format specification and the structured persona profile render only when asked, and both are labeled unvalidated. Production token ceilings are a separate budget and are not the default.

Flash Attention 2 did not load. Unsloth used the Xformers fallback. Transformers also warned that `max_length` remains set beside `max_new_tokens`. The short generations stopped on the requested cap.
