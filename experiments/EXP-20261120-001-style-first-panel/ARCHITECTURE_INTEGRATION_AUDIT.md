# Inference integration audit

The full hybrid has not been validated. No registered run loads checkpoint 250, the persona JSON, a format specification, dense retrieval, and LightRAG F-SOURCE in one generation.

## Entry points

| Path | What it actually loads | Checkpoint 250 | Persona JSON | Format spec | Dense index | LightRAG | October scores |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `generate.py` and `backend/main.py` | Ollama generation. Collection `lemkin_content`. `summarize_persona` on `data/persona_profile.json`. Rigid block from `formats/format_specs.yaml`. Audience, goal, and call to action. Retrieved chunks in the same prompt. | No | Yes, inside that Ollama prompt | Yes, the rigid YAML | `lemkin_content`, not `lemkin_train_only` | No | No |
| `host_finetune/compare_adapters.py` | Historical LoRA directories. One-line instruction. Optional factual excerpts and optional style text if the caller passes them. | Not the default adapters in this file | No | The medium table names format files; the one-line instruction does not paste the YAML | Optional, caller-supplied | Optional, caller-supplied | Separate scoring tools |
| Experiment scripts for checkpoint 250 | `FastLanguageModel` on `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` | Yes | No, until condition B of this run | No, until condition C of this run | Off in the style panels; on in the retrieval crosses | No | Yes, after generation, via `voice_distance` |
| `host_finetune/model_f_experiment/arms.py` | LightRAG hybrid retrieval. F-SOURCE renders primary source only. F-REL adds source-supported relationship lines. The adapter string in that file is `lemkin_lora_relabel`. | No | No | Graph-context prompt, not `format_specs.yaml` | Not the train-only Chroma collection | Yes, partial graph | Official scores are for F-REL, not for a checkpoint-250 cross |
| `host_finetune/persona_evaluator.py` | Describes the October policy. It does not generate. | No | Policy file only | Reads format rules for task success | No | No | The evaluator itself |

## Combinations that have actually run

| Combination | Evidence | Result that matters here |
| --- | --- | --- |
| Checkpoint 250, retrieval off, one-line prompt, October style | `EXP-20261114-004`, later blog panels, `EXP-20261119-001` | Reference condition. Style 0.568 on the 30-topic panel. |
| Checkpoint 250 plus `lemkin_train_only` dense hits | `EXP-20261114-004`, `EXP-20261119-001` | Style moved away. In the 2026-11-19 cross, every adapter was worse with the same notes than without them. |
| Checkpoint 250 plus two identical train excerpts | `EXP-20261119-001` | Did not improve style. Perspective got worse. |
| Base or relabel adapter plus dense retrieval | `EXP-20261114-004` | Dense helped the base and hurt both finetuned adapters. Neither overtook checkpoint 250 off. |
| Relabel adapter plus LightRAG F-REL | Official profile in `results/model-f-handoff-v1`. Partial index, 2,713 of 13,140 documents. | Not a checkpoint-250 result. |
| F-SOURCE generations | Model F arm code and unregistered source panels | Not jointly run with checkpoint 250, and not the published F-REL profile. |
| Ollama plus `lemkin_content` plus persona summary plus rigid format | `generate.py` | The demo path. It is not the measured checkpoint-250 system. |

## Combinations that exist only as separate pieces

- Checkpoint 250 with the compact persona paragraph. Condition B of this experiment is that measurement. On the eight development topics it did not beat the one-line prompt. See `STYLE_INTERVENTION_COMPARISON.md`.
- Checkpoint 250 with a flexible format paragraph. Condition C is that measurement. It is not the rigid YAML in `generate.py`, and it did not beat the one-line prompt.
- Checkpoint 250 with LightRAG F-SOURCE. Not run.
- Checkpoint 250 with persona, format, dense retrieval, and F-SOURCE together. Not run.
- Style-embedding retrieval of the RAGs to Style kind. Not run. The centroid selector in this experiment failed its own gate and was not generated.
- Activation steering. Not present in the generation path.

`persona_rag.py` is a separate rewrite/rerank script. It is not the scored retriever and it is not the Zerhoudi paper.

## What this audit does not do

The production application was not edited or deployed. The repository `generate.py` remains the older Ollama path.

## After this panel

Conditions B, C, D, and F were generated with retrieval off and scored against A. None cleared the pre-registered October style gate, so confirmation was not generated. LightRAG F-SOURCE, the rigid format YAML, and the persona-plus-retrieval production prompt were not part of this run. The full hybrid is still not jointly validated. The default measured configuration remains checkpoint 250, retrieval off, and the one-line prompt.
