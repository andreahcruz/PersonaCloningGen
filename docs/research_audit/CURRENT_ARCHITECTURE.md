# Current architecture

Audit date: 2026-11-14. This map is taken from executable code, configs, and registered experiment outputs. Planning documents are cited only where the code disagrees with them.

Two historical numberings were never merged (`docs/research/model_catalog.md`). Slides used M1 base, M2 prompt, M3 PersonaRAG, M4 QLoRA, and a proposed M5 LightRAG. A derived note used M0 base through M6 advanced adaptation. The scored comparison uses plain names in `results/model-f-handoff-v1/architecture_comparison.json`: Base, PersonaRAG, Relabel RAG off, Relabel + RAG, and Model F. The table at the end maps both schemes onto what actually runs.

## What a request does today

There are three generation paths, and they are not the same system.

1. The demo and API call `generate.py`. `backend/main.py` `generate` loads `data/persona_profile.json`, embeds `"{topic}. {goal}. Audience: {audience}."`, retrieves from Chroma, and calls Ollama. The default collection is `lemkin_content` (`generate.py` line 34). There is no LoRA load and no LightRAG route.
2. The scored comparison path is `compare_adapters.py`. It loads 4-bit Llama 3.1 8B plus a PEFT adapter and, only when retrieval is requested, reads the train-only Chroma collection selected by `host_finetune/rag_active.json`.
3. Model F is `host_finetune/model_f_experiment/`. One LightRAG hybrid query is turned into source-checked claims. Official profile F-REL adds a relationship line only when the endpoints and the predicate words occur in a retrieved passage. Generation uses `lemkin_lora_relabel`.

The November multitask adapter, checkpoint 250, is the retained research adapter. It is not what the demo serves, and it is not the generator in the official 120-draft Model F panel.

## Pipeline

### Raw collection — implemented, partial

Five JSONL files live under `data/`: `jasonlemkin_blog.jsonl`, `jasonlemkinlinkedin.jsonl`, `jasonlk_originals.jsonl`, `jasonmlemkinyoutubetranscripts.jsonl`, and `saastryoutubetranscripts.jsonl`.

`scrape_transcripts.py` is the only in-repo collector. It keeps selected Jason M. Lemkin and SaaStr YouTube titles. Blog, LinkedIn, and X files are already-collected JSONL. `dags/lemkin_pipeline_dag.py` can upload normalized raw objects to MinIO. X replies, reposts, and very short texts are dropped there.

### Cleaning and provenance — implemented

`spark_jobs/corpus_footer_scrub.py` strips footers, event promos, and LinkedIn chrome. `host_finetune/canonical_cleaning.py` is the record-level gate and assigns drop codes. `host_finetune/clean_scraped.py` writes `data/cleaned/` and does not edit the raw JSONL. `host_finetune/canonical_ids.py` and `host_finetune/build_provenance_sidecars.py` hash the content-bearing fields and can replay the later stages.

A second cleaner still exists. `spark_jobs/clean_and_embed.py` chunks text into word windows for the legacy `lemkin_content` collection. That path is not the train-only index.

### Attribution and classification — partial

Social authorship is a metadata rule, not a trained classifier. The repaired multitask pool in `experiments/EXP-20261111-007-multitask-preparation-repair/config/repair.py` keeps ordinary byline-free blogs under a user-attested policy, requires LinkedIn `author == "Jason M. Lemkin"`, and requires X `username == "jasonlk"` and not a reply or repost. Explicit collaboration and third-party bylines are excluded. Fifty-four uncertain records were withheld.

`host_finetune/quote_attribution.py` flags documents dominated by someone else's quotation. `host_finetune/instruction_resolve.py` records that a topic match is not an authorship proof. Ontology admission is stricter and is not wired to training: five blog candidates remain pending, with zero admitted documents (`experiments/EXP-20261108-004-ont-01-schema-admission`).

### Deduplication and splits — implemented

`host_finetune/split_groups.py` keeps a group in one split. Groups union token-set Jaccard at or above 0.8, the same source line, the same normalized title, and the same normalized output. Target shares are 80/10/10 by medium. Gold-family exclusion is not applied in this splitter. It is applied later, and only for retrieval, by `host_finetune/train_only_index.py`.

The persisted train-only collection has 21,193 documents (`experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`). The 21,194 figure is the 2026-10-04 exit log before `train_26148` was removed. The 30-topic gold file is unchanged. TASK-002 found 184 gold-family rows in the historical training selection. DEC-012 keeps that file as the fixed architecture benchmark and says those comparisons are benchmark-specific.

### Training data — implemented, several frozen derivatives

| Derivative | Where | What it actually is |
|---|---|---|
| October relabel file | `experiments/EXP-20261003-004-relabel-continuations/raw/dataset.jsonl` | 26,545 rows. Train split 21,377. Whole posts kept. Sentence-complete fragments relabeled as openings or continuations. Mid-sentence cuts and transcript fragments dropped. |
| Instruction pairs | `host_finetune/instruction_pair.py` | Blog-only rewrite. EXP-20261108-010 trained both arms for 1,130 steps. The complete-post writing interval included zero. |
| Full-document pilot | `experiments/EXP-20261110-010-full-document-pilot` | 384 train documents, one pass, 24 steps. No persona benefit. |
| Multitask plan | `experiments/EXP-20261111-007-multitask-preparation-repair` | 4,000 visits: 1,600 complete articles, 800 openings, 600 continuations, 700 X, 300 LinkedIn. 2,630 unique documents. |
| Square-root loss | `host_finetune/sqrt_length_loss.py` and EXP-20261113-001 | Same 4,000 visits. Measured and not retained. |
| Topic-free social | EXP-20261113-002 | Same targets. Only the 1,000 social instructions drop the topic. Not retained. |
| Auxiliary ablation | EXP-20261114-002 | Same 1,600 articles. 89 EchoSign or Adobe Sign auxiliary visits replaced. Not retained. |

`host_finetune/relabel_continuations.py` is the October label repair. Older chunk builders remain in `host_finetune/` and are not the November trainer.

### Persona profiles — implemented twice, neither is the ontology

`dags/lemkin_pipeline_dag.py` counts tokens, sentence-start bigrams, and a fixed phrase list, then writes `data/persona_profile.json`. `generate.py` turns the top counts into a voice paragraph and mixes it with retrieved chunks. That is the demo persona.

`persona_pipeline/jobs/persona_rag.py` is a different program. It rewrites a query with profile words, queries collection `lemkin_persona`, and reranks by vocabulary overlap. `docs/architecture/ARCHITECTURE.md` already says this is not a reproduction of Zerhoudi and Granitzer. It is not the scored 120-draft arm either.

### Embeddings and dense retrieval — implemented

The current embedder is Ollama `nomic-embed-text`, 768 dimensions. Train-only builds pass `num_gpu: 0`.

| Collection | Status | Role |
|---|---|---|
| `lemkin_content` | Legacy, still the demo default | Spark chunks. Not split-aware. |
| `lemkin_train_only` | Implemented | 21,193 train documents. Authority for the Model E count. |
| `lemkin_train_only_v2_shadow` | Implemented | Same governance. `rag_active.json` selects this for `compare_adapters.py`. |
| `lemkin_persona` | Separate | Used only by `persona_pipeline`. |

`compare_adapters.py` refuses `lemkin_content`. Retrieval is off unless the run asks for it. `train_only_index.format_factual_excerpts` labels hits as factual evidence, not as style examples.

### Graph retrieval versus ontology — graph partial, ontology missing

`host_finetune/lightrag_backend.py` builds HKU LightRAG 1.5.7 with Ollama `llama3.1` extraction, `nomic-embed-text`, and chunk size 400. The official snapshot has 27,797 nodes and 47,897 edges from 2,713 completed documents out of 13,140 eligible (`docs/final_report_support/00_executive_summary.md`). Entity descriptions are generated summaries. `host_finetune/graph_relationships.py` keeps an edge only when the endpoints and predicate words occur in a retrieved passage.

DEC-010 says LightRAG is a retrieval backend, not an ontology and not a new generator. Calling F-REL ontology-grounded overclaims. The check is string overlap, not a typed claim with polarity, time, quantity, or author endorsement.

`host_finetune/ontology_contract.py` defines `author_claim.v1` and `retrievable_assertions` (line 785). Nothing in generation or retrieval calls it. EXP-20261108-004 opened no model, no Chroma, and no DuckDB. Admitted documents and real assertions are zero. ONT-02 through ONT-06 are not started.

### Fine-tuning — implemented

The package trainer is `host_finetune/finetune.py` `main`. It loads `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (`host_finetune/config.py` lines 87–89), applies LoRA, and wraps the trainer with `train_on_responses_only` (line 479). Defaults are max length 512, rank 16, alpha 32, and the seven projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` (`config.py` lines 91–104). Prompt tokens are masked. The loss is token cross-entropy on assistant labels.

The October adapter is `host_finetune/output/lemkin_lora_relabel`, from EXP-20261003-005, best eval loss 1.3316 at step 2,674. Later runs do not overwrite it.

The November workers are experiment-local, not the package entry point. Checkpoint 250 forces the supervised-token count into `num_items_in_batch`, so the window is a token mean:

```205:209:experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config/worker.py
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None,**kw):
            if self.in_training_step:
                assert num_items_in_batch is not None and int(num_items_in_batch)==self.window_tokens,'loss normalization changed'
                report['resume_checks']['token_normalization']=True
            return super().compute_loss(model,inputs,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch,**kw)
```

Square-root weighting was a separate worker in EXP-20261113-001. It did not replace checkpoint 250. There is no completed pure per-example-mean run. Canonical one-pass chat tokenization was adopted inside the long-context experiments (DEC-019). DEC-018 says the older package preprocessing was not switched by that audit.

### Inference controls — measured, not a trainer

EXP-20261112-002 did not train. A longer article cap changed one clipped article from a length stop to an EOS stop and moved it farther from the requested length. The report's decision was not to treat that cap as a fix.

### Evaluation — implemented, with known holes

The active policy is `october-2026.v1` in `host_finetune/persona_evaluator.py` and `persona_evaluator.json`. It does not rescore old files. `host_finetune/unified_eval.py` keeps completion, copying, format, and grounding as gates. Style, perspective, writing, and task stay separate. Persona utility is 45/20/25/10 and stays null unless the gates and calibration pass. The historical judge on the 120-draft panel is `qwen2.5:14b`.

The November 24-prompt comparison did not score writing quality. Its report says calibration failed. The auxiliary-ablation report says the injection check was not passed. `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md` says the restored judge transport is CPU-tested and not judge-calibrated for injection. That is a limit on which October components can be filled. It is not a reason to change the rubric.

The 24-prompt suite has 6 distinct articles, 6 distinct openings, 1 X prompt copied six times, and 1 LinkedIn prompt copied six times (`experiments/EXP-20261114-002-auxiliary-exposure-ablation/final_report.md`). The summary file still records `n_clusters: 24` for the overall contrasts. The October policy already says repeated sources need source-family clusters. That suite did not collapse the copies.

### Deployment — partial and stale

`user_interface.py` imports `run_rag_pipeline`. `backend/main.py` does the same. Both use `lemkin_content` unless the environment overrides it. `host_finetune/watcher.py` can still launch `finetune.py` from the old MinIO sentinel. `register_ollama.py` and `merge_and_export.py` can merge an adapter to GGUF. The UI model list is not checkpoint 250 and is not F-REL.

The React demo is not in this tree. The executive summary says that service has no LightRAG route.

## M0–M6 against the code

| Label in the derived note | What exists | Status |
|---|---|---|
| M0 base | Unsloth Llama 3.1 8B Instruct, 4-bit. Scored as Base on the 120-draft panel. | Implemented and measured |
| M1 structured persona prompting | Demo voice paragraph from token counts. The unadapted comparator also receives an author-style prompt. There is no scored arm that is prompting alone, with retrieval off, under the October rubric, for the November adapter. | Partial |
| M2 vector PersonaRAG | The 120-draft name is a stand-in: base Llama, no adapter, train-only Chroma, top 4 (`docs/evaluation/UNIFIED_120_COMPARISON.md`). `persona_pipeline` is a third program and was not that arm. | The scored arm is dense retrieval. The paper's PersonaRAG and the vocabulary reranker are not that arm. |
| M3 ontology-grounded PersonaRAG | Contracts and validators only. | Missing |
| M4 QLoRA persona adaptation | October relabel adapter, measured. November checkpoint 250, measured on a 24-prompt suite, not on the 120-draft panel, not deployed. | Implemented |
| M5 hybrid QLoRA plus ontology or persona RAG | Relabel plus train-only dense retrieval is measured. Relabel plus LightRAG F-REL is measured. Neither uses the ontology, and neither uses checkpoint 250. | Partial, and the hybrid is the October adapter |
| M6 retrieval-aware adaptation such as RAFT | No training run puts retrieved documents in the supervision. | Missing |

## Official 120-draft panel

These are the all-draft means in `docs/final_report_support/00_executive_summary.md`, read from `results/model-f-handoff-v1/architecture_comparison.json`. No row leads every column. Model F persona utility is null. Eligible and all-draft writing quality for Model F are different denominators: 3.2662 on 67 drafts and 3.1653 on 120.

| Architecture | Eligible | Completion | Grounding | Writing | Style distance | Task |
|---|---:|---:|---:|---:|---:|---:|
| Base | 45 | 0.375 | not scored | 3.578 | 1.043 | 0.743 |
| PersonaRAG stand-in | 57 | 0.592 | 0.833 | 3.599 | 0.906 | 0.725 |
| Relabel, retrieval off | 77 | 0.658 | not scored | 3.000 | 0.750 | 0.701 |
| Relabel + dense RAG | 72 | 0.700 | 0.883 | 2.896 | 0.805 | 0.709 |
| Model F, F-REL | 67 | 0.700 | 0.817 | 3.165 | 0.739 | 0.695 |

On Model F, 52 of 120 drafts contain a quantity the checker could not find in the topic, accepted claims, or grounding lines. Forty-three of those 52 still passed the judge grounding gate. Judge grounding is not factual reliability.
