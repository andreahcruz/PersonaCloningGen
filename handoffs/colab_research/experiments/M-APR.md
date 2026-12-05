# M-APR — Authorial perspective reframing

Legacy handoff number 8. Canonical id: `M-APR`.

## Research context

- Paper: Wang, Zhang, Agrawal, Gao, Song, and Chen, CharacterBot / Beyond Profile. The library filename says Li. Local path: `docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf`. Manifest id ART-fa405cc90a, SHA-256 `1dc35ed3c0b3036f83b2b711aad30765c7a4d44d688c15ee19372a21216cca26`.
- The paper's APR step paraphrases first-person essays into third-person text with explicit attribution ("Lu Xun believed"). It is a data transform used before other training tasks. It is not a standalone model.
- Hypothesis: third-person attributed paraphrases of Lemkin essays change October perspective relative to an untransformed control, without moving claims onto other speakers.
- Applicability: the local prompt in `experiments/EXP-20261122-006-apr-pilot/config/apr_prompt.py` changes the language to English and keeps quoted speakers' names. That is an adaptation, not Table 14 as printed.

## Current status

- Registry status 2. `EXP-20261122-006` is `incomplete`. No APR file has been written and no model was loaded.
- The transcribed prompt is reusable. The 1,829-row train list is `experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl` (SHA-256 `1ca427cfcbd087a908af0cd7b38abfbe6efeaca13bc0128d17bf7575b9c75961`). Do not paraphrase validation or test blogs into a training set.
- Outstanding: attribution review, a checked paraphrase file, and only then an optional SFT. Do not use unreviewed paraphrases as perspective labels.

## Implementation

- Input: one train-owned article. Output: a third-person paraphrase that attributes Lemkin's viewpoints to Lemkin and leaves other speakers' claims with those speakers.
- A paper-faithful run builds that dataset and trains with the paper's task mix. A project adaptation may score the paraphrases themselves with `october-2026.v1` before any training.
- Initialization: start from `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` if the experiment is "does APR training help." Use checkpoint 250 only for an experiment that asks whether APR improves the retained adapter, and say which question it is.
- Compute: prompt rendering is CPU. Paraphrase generation and any SFT need a GPU. Free-tier Colab may finish a handful of paraphrases and will not match the local 250-step multitask run.
- Smoke: `python handoffs/colab_research/scripts/run_method.py --method M-APR` renders the existing prompt on a synthetic sentence.

## Evaluation

- Baseline: checkpoint 250, one-line blog prompt, retrieval off, on validation titles.
- Metrics: October style and perspective through `host_finetune.persona_evaluator`. Also count attribution errors by hand on a sample. Do not invent an APR score.
- Ablations: original wording versus English-adapted wording; paraphrase-only versus paraphrase-then-SFT.
- Failure: a paraphrase that assigns a guest's claim to Lemkin, or any use of the 32-topic test to choose the paraphrase prompt.
- Improvement claim: a paired validation interval whose direction and width are reported from the October scorer. A rendered prompt is not that claim.

## Completion criteria

- Working: the transform writes a reviewed JSONL with source ids and no validation or test ids.
- Valid experiment: frozen October metrics on validation titles, raw paraphrases, and the fidelity label `adapted` until the Chinese Table 14 procedure is followed as printed.
- Submit: `result.json`, `SUMMARY.md`, `raw/outputs.jsonl`, and the paraphrase manifest.
