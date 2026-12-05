# Model and pipeline audit

Read-only check before this run’s generations. Working code is distinguished from components that exist but were not the scored path.

## Inference that this run uses

`config/generate.py` loads Unsloth `FastLanguageModel` in 4-bit, one arm at a time, `max_seq_length=8192`, then samples with the constants in `host_finetune/compare_adapters.py`: temperature 0.7, top-p 0.9, repetition penalty 1.15. The prompt is the Llama 3.1 chat template with a single user turn. Stop metadata comes from `host_finetune/generation_diagnostics.py`.

The base arm is `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` with no adapter. Checkpoint 250, seed 43, and blog-only step 215 are the three adapter directories named in `OVERNIGHT_EXECUTION_PLAN.md`. File hashes are checked at load.

`experiments/EXP-20261117-001-production-inference/config/budget_pilot.py` is the earlier checkpoint-250 helper. Its window is 4,096, so this run does not call it. The decoding constants are the same.

## Retrieval that this run uses

`host_finetune/train_only_index.query_excerpts` on Chroma collection `lemkin_train_only` at `host_finetune/output/chroma_lemkin_train_only`. Query embeddings are `host_finetune/canonical_embeddings.embed_texts(..., cpu=True)` through local Ollama `nomic-embed-text`. The freeze script asks for 12 blog hits and keeps 4 after dropping the prompted document, its `group_id`, a title-trigram overlap with the prompted title, and any 8-gram overlap with the held-out article body.

`host_finetune/rag_runtime.py` selects v1 or v2 from `rag_active.json`. EXP-20261114-004 recorded that the active pointer was v2 and was not the scored arm. This run calls the v1 collection directly.

## Components that exist and are not used here

- `persona_pipeline/jobs/persona_rag.py` is a separate pipeline. It is not the dense arm scored in EXP-20261114-004 and it is not Zerhoudi PersonaRAG.
- LightRAG Model F / F-SOURCE is a partial graph index used with the October relabel adapter. This run does not query it.
- Style-exemplar retrieval is not an implemented, validated selector. A later condition C, if time remains, is a minimal frozen-excerpt adapter, not a claim that a style retriever already existed.
- The all-blog adapter from EXP-20261117-006 is excluded. Its notes say validation and test blogs in that file were training text.

## Style and factual scoring

October style and perspective stay in `host_finetune/voice_distance.py` and are called, not edited. Fixed-length style is `eval_tools/voice_fixed.py`. The new diagnostic in `config/prepare.py` counts unsupported URLs, money strings, long numbers, capitalized name spans, first-person event candidates, stock openings, 12-gram copying, 8-gram repetition, and sentence-final punctuation. Unsupported means the surface string is absent from the prompt, the frozen evidence, and, when scoring saved drafts, the held-out source. It does not mean the statement was shown to be false. A first-person event match is a candidate, not a hallucination label.

## Known limits of the topic freeze

The pool is validation-admitted blog rows in the EXP-20261111-007 ledger, excluding the frozen test ids and any group that appears in the first 4,000 rows of the multitask execution file or in the blog-only training file. A title is dropped when at least 60% of its title trigrams also appear in the training-title trigram set. The final test file and the previously scored 32-prompt validation file are not in the 12 or the 24 (`previously_scored_validation` is 0 on both freezes). Near-duplicate control is title trigrams plus family id. Body cosine against every training article was not recomputed.
