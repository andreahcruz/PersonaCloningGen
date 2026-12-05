# Audit, 2026-11-22

Classifications use the files that were opened. A presentation or older handoff is historical when a later experiment file disagrees with it.

## VERIFIED

- Branch recorded in `docs/project/state.json`: `codex/ft-mtask-01`. Commit recorded there: `2793adef040fa4461931ecd5c5ceb32bf390fc6e`. The worktree was already dirty before this package.
- Checkpoint 250 directory: `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`.
- `adapter_model.safetensors` SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, 83,946,192 bytes. This matches segment-006 `final_report.md` and `research_campaign/METHOD_REGISTRY.json`.
- Adapter config: Llama causal LM, LoRA r=16, alpha=32, dropout 0, target modules `up_proj`, `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `down_proj`, PEFT 0.19.1. Base id written in the config is the local snapshot of `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` at revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. The config field `revision` is null.
- Training rows in `execution_dataset.jsonl`: 4,016 lines, SHA-256 `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922`. Task counts: 1,600 `complete_article`, 1,000 `complete_short`, 800 `opening`, 600 `continuation`, 16 `validation`.
- Segment-006 validation losses: 2.880375862121582 at step 50, 2.777651786804199 at 100, 2.7224552631378174 at 150, 2.7068326473236084 at 200, 2.7042057514190674 at 250.
- Active evaluator profile `october-2026.v1` in `host_finetune/persona_evaluator.json`.
- 30-topic gold SHA-256 matches `state.json`: `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`, 30 lines.
- 32-topic test SHA-256 `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5`, 32 lines.
- Included train file: 1,829 lines, SHA-256 `1ca427cfcbd087a908af0cd7b38abfbe6efeaca13bc0128d17bf7575b9c75961`.
- Family split SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`.
- Cleaned blogs: 3,466 lines. Raw blogs: 3,502 lines.
- Method registry ids for this assignment are `M-APR`, `M-ZEROSTYLUS`, `M-PERSONARAG`, `M-RAGS-STYLE`, `M-LIGHTRAG`, `M-ONTOLOGY`, `M-CHEN-PROMPT`, `M-ELICIT`, `M-LOGIC`, `M-PERFINE`. The numbers 8, 16, 18, 19, 20, 21, 26, 27, 28, and 29 are not registry ids.
- Local PDFs exist for APR (`[005]`), ZeroStylus (`[046]`), PersonaRAG (`[044]`), RAGs to Style, Wegmann 2022, LightRAG (`[113]`), Chen (`[059]`), and eliciting prompts (`eliciting-2606.05716.pdf`).
- `EXP-20261122-001` notes: centroid k=1 was `blog:2724` for every title; Flan-T5 was not trained; neither arm was promoted.
- `EXP-20261122-002` notes: no drafts, because Figure 1, Table IV, and the appendix are absent from arXiv v1.
- `EXP-20261122-006` manifest: incomplete, no APR dataset, model not loaded. The English prompt file exists.
- LightRAG directories `artifacts/lightrag/model_f/storage` and `storage_expand_v1` exist on this workstation.
- `*.safetensors` is gitignored, so the adapter weights are not in Git.

## HISTORICAL

- October relabel training in `EXP-20261003-005`: best eval loss 1.3316 at step 2674. The manifest left the adapter hash pending. Those weights were not found here.
- Model F / F-REL in `results/model-f-handoff-v1` and the research review: partial graph, 2,713 of 13,140 documents, measured on the October relabel adapter.
- `EXP-20261121-008` pooled and paired October figures. The test is spent.
- `persona_pipeline/jobs/persona_rag.py`: vocabulary rerank, cited by the registry as a different system.
- Dense collection `lemkin_train_only`, 21,193 documents, from `EXP-20261004-009`.
- ONT-01: contracts tested, five candidates pending, zero admitted documents (`EXP-20261108-004`).

## MISSING

- October relabel adapter directory `host_finetune/output/lemkin_lora_relabel`.
- A shared download URL for checkpoint 250. The bytes exist locally and must be uploaded by the owner. No token was added to this package.
- ZeroStylus template extraction.
- PersonaRAG agent implementation.
- Chen prompt strings in the deposited v1 files.
- Style-eliciting decoder and 1,010-feature inventory.
- A LOGIC paper and a PerFine paper.
- A portable LightRAG export. The graph is on the workstation and was not copied.
- Colab GPU execution of the Transformers/PEFT loader. Not run.

## UNRESOLVED

- Whether the Unsloth training kernel and the Colab Transformers/PEFT loader match token-for-token. Not tested.
- Logical coherence and factual attribution on the spent 32-topic comparison.
- Whether the partial LightRAG graph can be queried without Ollama after an export.
- The exact public card for the Wegmann checkpoint used in `EXP-20261122-001`. The pilot notes say it was loaded; this package does not vendor those weights.
- WAVE-B-01 was `in_progress` on content-derived reverse instructions when this package was written. That work is outside this handoff and was not changed.

## Not claimed

No new training, no frozen-test generation, and no edit to October metric code.
