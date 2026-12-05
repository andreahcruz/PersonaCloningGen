"""Write the ten method pages from the verified registry facts."""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "experiments"

PAGES = {
    "M-APR": """# M-APR — Authorial perspective reframing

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
""",
    "M-ZEROSTYLUS": """# M-ZEROSTYLUS — Zero-shot hierarchical templates

Legacy handoff number 16. Canonical id: `M-ZEROSTYLUS`.

## Research context

- Paper: Wu and Deng. Local path: `docs/research/papers/[046] Wu 2025 - Long Text Style Transfer Dual-Layered.pdf`. Manifest SHA-256 `d7bc83d0bbcb89f4377d6e0bd22cca68a3bd00253fabd8a2c93985d92866e27a`.
- Mechanism recorded in the registry: sentence and paragraph templates, no fine-tuning. Their 6.90 versus 6.70 figures are on their own scale and are not October scores.
- Hypothesis: filling their template hierarchy at inference moves October style relative to the one-line prompt.

## Current status

- Registry status 2. No project implementation and no extracted template file.
- Previous pilots do not exist. Do not treat any prompt already in the repository as ZeroStylus.
- Reusable: checkpoint-250 inference and the October scorer. Missing: the template procedure copied from the paper into `handoffs/colab_research/configs/zerostylus_templates.json`.

## Implementation

- Paper-faithful: extract the sentence-level and paragraph-level templates from the PDF, store them verbatim, and apply them with no gradient update.
- Project adaptation, labeled as such: map blog length onto their paragraph slots. Do not add LoRA and still call the run ZeroStylus.
- Initialization: inference on the base Llama 3.1 snapshot tests the templates. Inference on checkpoint 250 tests templates on the retained persona model. Record which one.
- Compute: free-tier GPU is appropriate for a 12-title validation smoke after the templates exist. CPU generation is possible and slow.
- The smoke entry point stays blocked until the template file exists.

## Evaluation

- Baseline: same model, one-line prompt, retrieval off.
- Metrics: October style, perspective, and completion. Keep their paper scale out of the project table unless the paper's judges are actually run.
- Ablations: sentence template only, paragraph template only, both.
- Failure: templates written from memory, or a fine-tune labeled ZeroStylus.
- Improvement: paired October interval on validation titles. The paper's 0.20 point gap is not evidence on this corpus.

## Completion criteria

- Working: the JSON template file quotes the paper and the generator uses only those strings.
- Valid experiment: validation drafts, seeds, and October scores, with fidelity `paper_templates` or `adapted_length_mapping`.
- Submit the template file, raw drafts, and `result.json`.
""",
    "M-PERSONARAG": """# M-PERSONARAG — User-centric retrieval agents

Legacy handoff number 18. Canonical id: `M-PERSONARAG`.

## Research context

- Paper: Saber Zerhoudi and Michael Granitzer, PersonaRAG. Local path: `docs/research/papers/[044] Zerhoudi 2024 - PersonaRAG.pdf`. Manifest SHA-256 `20c2e8ecd6ad4857b568745222e1fe070f10f31db95702ac8cc7e58eba4326ff`. The manifest notes a local v2 dated 15 Jan 2026.
- Mechanism: user-centric agents adapt retrieval and generation from interactions. The paper's reported task is QA, not blog style.
- Hypothesis: an agent loop that updates retrieval from Lemkin interaction history changes October style or claim support relative to retrieval off. That transfer is an adaptation and must be labeled.

## Current status

- Registry status 1. `persona_pipeline/jobs/persona_rag.py` is a vocabulary rerank. The registry and the research review both say it is not this paper.
- Dense retrieval (`M-DENSE`, `lemkin_train_only`, 21,193 documents) is also a different system.
- No PersonaRAG agent loop, memory store, or QA evaluation exists here.

## Implementation

- Read the paper's agent loop before writing code. Implement the agents as separate roles with a logged interaction state.
- Practical adaptation: restrict the document pool to train-owned ids from the family split. Never retrieve the 32-topic test or the gold-family exclusions.
- Do not call `persona_rag.py` as the method. A Colab port may use an embedded Chroma collection or a FAISS index built in the session. It must not call the workstation Chroma server.
- Initialization: the paper does not start from checkpoint 250. Use the Llama 3.1 base snapshot unless the question is "do these agents help the retained adapter."
- Compute: agent calls on a free-tier GPU. Index construction for 21,193 documents may exceed a free session; start from a declared train subset and record the subset hash.

## Evaluation

- Baselines: retrieval off; existing dense train-only retrieval as a named control, not as PersonaRAG.
- Metrics: October style and claim labels when retrieval is on. The paper's QA metrics stay in a separate table.
- Ablations: one agent versus the paper's full loop; frozen history versus updated history.
- Failure: reporting the vocabulary rerank or Model E as PersonaRAG.
- Improvement: a paired validation difference against retrieval off, with the agent trace saved per example.

## Completion criteria

- Working: a run log shows each agent step and the retrieved train ids.
- Valid experiment: fidelity `paper_agent_loop` or `adapted_blog_transfer`, October scores, and an explicit statement that `persona_rag.py` was not the system.
- Submit traces, retrieved ids, and `result.json`.
""",
    "M-RAGS-STYLE": """# M-RAGS-STYLE — Wegmann centroid retrieval

Legacy handoff number 19. Canonical id: `M-RAGS-STYLE`.

## Research context

- Paper: local `research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf`. Documents are ranked by cosine similarity to the mean Wegmann style embedding. The paper also fine-tunes Flan-T5.
- Wegmann et al. 2022 is local: `research_campaign/papers/wegmann-2022.repl4nlp-1.26.pdf`.
- Hypothesis: one train-owned exemplar chosen by that centroid moves checkpoint 250 closer to the October style profile than retrieval off.

## Current status

- Registry status 5, adapted, not an exact reproduction. `EXP-20261122-001` scored 36 validation drafts. Centroid rank was document `blog:2724` for every title. BM25 returned other documents and lowered topic coverage. Neither arm was promoted. Three BM25 drafts and one centroid draft stopped at 2,008 tokens.
- Flan-T5 training was not run. This pilot is not the paper's full result.
- Reusable: the experiment notes, checkpoint 250, and the October scorers. The no-retrieval drafts were copied from `EXP-20261121-007`.

## Implementation

- Paper-faithful remainder: fine-tune Flan-T5 as the paper specifies, on a style corpus that is not the spent 32-topic test. That is a separate GPU job.
- Controlled follow-up that is still not Flan-T5: repeat centroid retrieval with k greater than 1, or exclude the single dominant document, and generate again from checkpoint 250.
- Colab can rank with the Wegmann encoder if that checkpoint is downloaded from its public id. Do not point at a workstation Hugging Face cache path.
- Compute: ranking can be CPU. Generation wants a free-tier GPU. Flan-T5 training may need a paid GPU.

## Evaluation

- Baseline: checkpoint 250, one-line prompt, retrieval off. BM25 is a second control, not the paper method.
- Metrics: October style, perspective, topic coverage, and completion. Report the retrieved id per title.
- Ablations: k=1 versus k>1; centroid versus BM25; generation model held fixed.
- Failure: calling the pilot a successful replication, or training Flan-T5 on held-out targets.
- Improvement: a new validation interval that excludes zero in the favorable direction. The existing pilot did not establish that.

## Completion criteria

- Working ranking: every title logs the embedding model id and the retrieved train ids.
- Valid experiment: new drafts under a new `experiments/EXP-*` id, fidelity `adapted_ranking` or `flan_t5_reproduction`.
- Submit retrieval logs, raw drafts, and October summaries. Leave `EXP-20261122-001` unchanged.
""",
    "M-LIGHTRAG": """# M-LIGHTRAG — Graph retrieval

Legacy handoff number 20. Canonical id: `M-LIGHTRAG`.

## Research context

- Paper: Guo et al., LightRAG. Local path: `docs/research/papers/[113] Guo 2025 - LightRAG Simple and Fast Retrieval-Augmented Generation.pdf`. Manifest SHA-256 `bd72eebf611df1366b251c16ce4eac7aac699e519783c586feb2c5c43899347a`.
- Mechanism: graph retrieval with local and global queries. Project profile F-REL adds a source-word check before relationship lines can support a claim. DEC-010 says this graph is not an ontology.
- Hypothesis for a future cross: F-REL context changes October claim support or style for checkpoint 250 relative to retrieval off. That cross has not been run.

## Current status

- Registry status 5 for F-REL on the October relabel adapter. Official numbers live in `results/model-f-handoff-v1`. The research review records a partial index, 2,713 of 13,140 eligible documents, 27,797 nodes, and 47,897 edges.
- Local graph directories exist at `artifacts/lightrag/model_f/storage` and `artifacts/lightrag/model_f/storage_expand_v1`. They are not in this handoff zip. Query code in `host_finetune/lightrag_backend.py` expects LightRAG 1.5.7 and, historically, a local Ollama model `llama3.1:latest` plus `nomic-embed-text`.
- Checkpoint 250 has not been crossed with this index. The October adapter weights were not found in the workspace during packaging.

## Implementation

- Continue indexing only from train-owned documents. Do not add held-out blogs to the graph.
- Colab port: export `graph_chunk_entity_relation.graphml` or the LightRAG working directory and query it with the LightRAG package in the notebook. Replace Ollama with a Hugging Face extract/embed model and record that substitution. Do not claim the substitution is F-REL until the same source-word check is applied.
- A coverage check counts indexed document ids against the eligible train list before any new generation.
- Compute: a partial graph query can fit a CPU session. Rebuilding the graph does not fit free-tier Colab. Generation of a checkpoint-250 cross needs a GPU and the exported adapter.
- Initialization: F-REL's measured profile used the October adapter. A checkpoint-250 cross is a new experiment, not a rerun of Model F.

## Evaluation

- Baselines: retrieval off on the same generator; dense train-only retrieval as a named control.
- Metrics: October claims when retrieval is on, plus index coverage. Style remains the October distance.
- Ablations: naive versus hybrid mode; relationship lines on versus off.
- Failure: treating F-REL as an ontology result, or as a checkpoint-250 result.
- Improvement: a new registered run. The existing F-REL table stays the October-adapter result.

## Completion criteria

- Working: a coverage report with indexed ids and a query that returns passages without calling the workstation.
- Valid experiment: generator, graph hash, mode, and October scores recorded together.
- Submit the coverage file, query log, and `result.json`. Do not overwrite `results/model-f-handoff-v1`.
""",
    "M-ONTOLOGY": """# M-ONTOLOGY — Ontology-grounded claim retrieval

Legacy handoff number 21. Canonical id: `M-ONTOLOGY`.

## Research context

- No ontology-RAG method PDF is registered. Survey item `[117]` only names OG-RAG. The project design is `docs/architecture/ONTOLOGY_PLAN.md`, DEC-013, and `docs/architecture/ONTOLOGY_HANDOFF.md`.
- Mechanism: typed claims admitted from train-owned documents, then retrieved as claims. A LightRAG graph is not this store.
- Hypothesis: admitted claims improve October claim support relative to dense passage retrieval without changing style by topic overlap alone.

## Current status

- Registry status 2. ONT-01 contracts are tested. `EXP-20261108-004` has five pending candidates, zero admitted documents, and zero real assertions.
- ONT-02 through ONT-06 are not authorized implementation tasks.
- Reusable: `host_finetune/ontology_contract.py` and the ontology tests. Nothing is retrievable yet.

## Implementation

- Do not start extraction in this package. The next scientific step is human admission of the five pending candidates, then store and retrieval exits described in `docs/architecture/ONTOLOGY_HANDOFF.md`.
- A paper-faithful OG-RAG system is not specified locally. If that paper is added later, implement it under a new method id. Do not rename ONT-01 to OG-RAG.
- Colab can run the existing contract tests on CPU. It cannot evaluate retrieval until admitted claims exist.
- Initialization: not applicable until a generator experiment is authorized. Checkpoint 250 is not an ontology.

## Evaluation

- Baselines, after admission: no retrieval, and dense train-only passages.
- Metrics: October claim labels. Unsupported claims stay `not_established`. Topic overlap is not support.
- Ablations: claims alone versus claims plus source spans.
- Failure: indexing unadmitted blogs, or reporting LightRAG as ontology RAG.
- Improvement: cannot be claimed with zero admitted documents.

## Completion criteria

- Working implementation of retrieval waits on a non-empty admitted store.
- This handoff's valid action is a CPU contract check plus a written admission gap. That action is not a retrieval result.
- Submit the contract-check log. Do not write claims into the ONT-01 experiment directory.
""",
    "M-CHEN-PROMPT": """# M-CHEN-PROMPT — Controlled prompt comparison

Legacy handoff number 26. Canonical id: `M-CHEN-PROMPT`.

## Research context

- Paper: Ziyang Chen and Stylios Moscholios, arXiv:2410.03848v1. Local path: `docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf`. Manifest SHA-256 `08113810127e3ccc919684f9cfddecd96bd4a0f4686b8a893452f33c8d238b38`.
- Task 2 compares a standard prompt, a chain-of-thought plan, and a four-prompt tree-of-thoughts procedure.
- Hypothesis: those three strings change checkpoint 250 relative to the one-line prompt.

## Current status

- Registry status 7. `EXP-20261122-002` generated no drafts.
- Figure 1, Table IV, and the appendix are absent from the arXiv v1 PDF, HTML, and source tarball. The note is `research_campaign/CHEN_PROMPT_REPLICATION.md`.
- Invented prompts were correctly not substituted. There is no result to consolidate.

## Implementation

- Obtain the camera-ready or another version that contains Figure 1, Table IV, and the appendix. Store it beside the v1 PDF and hash it.
- Transcribe those strings into a config file. Then run the three arms on validation titles.
- A project-specific prompt set may be run as fidelity `project_prompts`. It must not be labeled Chen 2024.
- Compute: three short validation arms fit a free-tier GPU once the strings exist. The blocked smoke does not need a GPU.
- Initialization: the comparison of prompts belongs on one frozen generator. Checkpoint 250 is the project generator. The base model is the paper-style control if the paper used an unadapted model.

## Evaluation

- Baseline: the repository one-line blog prompt, same decoding as `host_finetune.compare_adapters.py` (temperature 0.7, top-p 0.9, repetition penalty 1.15).
- Metrics: October style, perspective, and completion. No new rubric.
- Ablations: the paper's three arms only, after the strings exist.
- Failure: drafting from a prompt that is not in the paper, then citing Chen.
- Improvement: not available. The experiment has no drafts.

## Completion criteria

- Working: the three prompt strings match a deposited source file that contains the figure and table.
- Valid experiment: validation generations under a new experiment id. Leave `EXP-20261122-002` as the blocked record.
- Submit the source hash, the three strings, raw drafts, and October scores.
""",
    "M-ELICIT": """# M-ELICIT — Style-eliciting prompts

Legacy handoff number 27. Canonical id: `M-ELICIT`.

## Research context

- Paper: local `research_campaign/papers/eliciting-2606.05716.pdf`.
- Mechanism: a decoder turns a style vector into a natural-language prompt. The registry also names a 1,010-feature inventory.
- Hypothesis: a prompt produced by that decoder moves October style relative to the one-line prompt. Hand-written "write like Lemkin" text is not this method.

## Current status

- Registry status 2. The PDF is local. The decoder weights and the feature inventory are not in the repository.
- No elicitation pilot was run. Do not relabel `M-CHEN-PROMPT` or the one-line prompt as elicitation.

## Implementation

- Paper-faithful: obtain the decoder checkpoint and feature inventory, encode train-owned style examples, decode a prompt, and generate with that prompt.
- Practical stop: if the decoder cannot be downloaded, record the missing URL and stop. A manually written style prompt is a different experiment (`project_style_prompt`).
- Dependencies: the decoder's base model, the feature schema, and a generator. Declare each hash.
- Compute: decoder inference may fit a free-tier GPU. Training a new decoder does not.
- Initialization: the decoder is the method. The generator can be the base Llama snapshot or checkpoint 250; those answer different questions.

## Evaluation

- Baseline: one-line prompt on the same generator.
- Metrics: October style and perspective. The paper's metrics stay in a second table if they are computed.
- Ablations: decoded prompt versus one-line; feature subset versus full inventory, only if the paper defines the subset.
- Failure: a hand-written prompt reported as the decoder output.
- Improvement: a validation interval after the real decoder has run.

## Completion criteria

- Working: the saved prompt is the decoder output, with the decoder hash in `result.json`.
- Valid experiment: validation drafts and October scores, fidelity `decoder` or an explicit non-claim.
- Submit decoder id, feature hash, prompts, drafts, and scores.
""",
    "M-LOGIC": """# M-LOGIC — Long-form outline planning

Legacy handoff number 28. Canonical id: `M-LOGIC`.

## Research context

- The registry has no PDF. An arXiv query for `LOGIC` returned logic-programming titles, which were not used.
- A title-derived outline is not this method. `EXP-20261122-007` says its planner is not a LongForm or Panza reproduction, and it is not LOGIC either.
- Hypothesis: cannot be stated from a paper the project does not have.

## Current status

- Registry status 7. Accessibility failure.
- No code, dataset, or pilot belongs to this id.
- Reusable later: validation titles and the October scorer, after a paper is identified.

## Implementation

- Find the paper the earlier handoff meant. Store the PDF under `research_campaign/papers/` and add a registry row update in a separate change. Until that file exists, do not implement a planner under this id.
- There is no faithful algorithm to port and no justified Colab adaptation.
- Compute: none until the paper names its models.
- Initialization: unspecified. Do not default to checkpoint 250 and call the result LOGIC.

## Evaluation

- No comparison is authorized under this name.
- Failure: any generated outline labeled LOGIC.
- The smoke record stays `blocked`.

## Completion criteria

- Working implementation does not exist.
- The completed action for this package is the blocker record.
- Submit that record. A later paper acquisition is a new task.
""",
    "M-PERFINE": """# M-PERFINE — Iterative personalization

Legacy handoff number 29. Canonical id: `M-PERFINE`.

## Research context

- The registry has no PDF. The PerFine query returned arXiv:2510.24469, which has a different title and was not accepted.
- Iterative rewrite of a draft is not PerFine unless the paper says so.
- Hypothesis: cannot be stated from a paper the project does not have.

## Current status

- Registry status 7. Accessibility failure.
- No profile store, refinement loop, or pilot is registered for this id.
- Rejected rewrite files from `EXP-20261117-003` are not a PerFine dataset.

## Implementation

- Identify and store the paper before writing a loop. Do not implement a generic critique-and-revise cycle under this name.
- `M-CPE-RL` is a different local paper (`research_campaign/papers/critique-post-edit-2510.18849.pdf`) and is not part of this ten-method assignment.
- Compute: unspecified until the paper lists its models and whether it trains.
- Initialization: unspecified. Checkpoint 250 is not a PerFine checkpoint.

## Evaluation

- No metric is authorized under this name.
- Failure: a refinement loop reported as PerFine, or training on the rejected rewrite pairs.
- The smoke record stays `blocked`.

## Completion criteria

- Working implementation does not exist.
- The completed action is the blocker record with the rejected arXiv id named.
- Submit that record. Do not fill the metric fields.
""",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for method_id, text in PAGES.items():
        (OUT / f"{method_id}.md").write_text(text.strip() + "\n", encoding="utf-8")
    print(len(PAGES))


if __name__ == "__main__":
    main()
