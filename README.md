# Jason Lemkin persona generation (DATA 298B)

This repository builds a writing system for Jason Lemkin / SaaStr prose. The research corpus includes blog posts, LinkedIn posts, X posts, and YouTube transcripts. The production writer supports three mediums: blog, LinkedIn, and X.

The objective is a usable writer that can draft in those mediums from a user request, with optional related-source display that does not change the draft. Retrieval, persona profiles, style exemplars, and graph conditioning were measured and were not selected as mandatory production conditioning.

## Production writer

The production writer is **Joint735**, the frozen DPO adapter at `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735`.

| Identity | Value |
|---|---|
| Directory hash | `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43` |
| Weight sha256 | `9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23` |
| Base model | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` |
| Base revision | `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` |
| Backend | transformers 4-bit NF4, double quantization, bfloat16 compute, then `PeftModel` |

The adapter files are local. They are not modified by the application. This publication did not reload the weights to generate new samples.

```mermaid
flowchart LR
    request[User request] --> prompt[Medium line plus the request]
    prompt --> writer[Joint735]
    writer --> draft[Draft]
    draft --> checks[Heuristic validation]
    request --> lookup[Optional train-only dense lookup]
    lookup --> sources[Related passages shown separately]
```

The lookup does not connect to the prompt.

### Inference contract

The contract is the corrected single-BOS path from `experiments/EXP-20261204-006-joint735-hybrid-benchmark`. The chat string comes from `apply_chat_template(..., tokenize=True, add_generation_prompt=True)`. That path keeps one beginning-of-sequence token, id 128000. A second beginning-of-sequence token is rejected.

| Setting | Value |
|---|---|
| Temperature | 0.7 |
| Top-p | 0.9 |
| Repetition penalty | 1.15 |
| Stop ids | 128001 and 128009 |
| Excluded stop id | 128008 |
| Total sequence budget | 4096 |
| Blog new-token ceiling | 2560 |
| LinkedIn new-token ceiling | 768 |
| X new-token ceiling | 256 |

Medium lines, and only these lines, are the system text:

- `Medium: blog.`
- `Medium: linkedin. Do not exceed 3000 characters.`
- `Medium: x. Do not exceed 280 characters.`

The user turn is the request text. For every medium the prompt disables dense RAG injection, LightRAG injection, style exemplars, persona profiles, detailed format guidance, and PersonaRAG.

### Show related sources

The control is optional and defaults to off. When it is on, the app queries the existing train-only dense index, collection `lemkin_train_only`, and shows passages beside the draft. A passage is shown when it shares at least two content words with the request. Otherwise the app says that no relevant source is available.

Displayed fields are the source id, title, link, date, and excerpt when the index or the assignment file has them. The train-only index stores the source id, medium, and text. Titles come from the assignment file when that file is present. Links and dates are shown when a record carries them. This index does not store links or dates, so those fields are marked unavailable rather than invented.

The same lookup can run before generation. After a draft exists, turning the control on or off does not regenerate the draft, change the writer, change the prompt, change decoding, or change the seed.

Related passages are retrieved independently for reference. They do not verify the generated draft, and factual claims may require independent verification.

They are not labeled as citations. Enabling the control is not described as an improvement in grounding.

### Output validation

The draft is not truncated, rewritten, or fact-corrected. The checks reuse the existing length helper, `completion-assessment.v2`, the instruction-judge repetition caps as warnings only, and the deterministic quantity helper. They report:

- word count and character count
- platform length compliance, 280 characters for X and 3000 for LinkedIn
- a potential incomplete ending
- a repetition warning
- quantities in the request that are missing from the draft
- quantities in the draft that are not in the request

Those are heuristic warnings. They are not a verified factual assessment. No second model judges or rewrites the draft.

### Launch

From the repository root, with the host environment installed:

```powershell
host_finetune\.venv\Scripts\activate
streamlit run user_interface.py
```

The page has medium, request, Generate, Show related sources, the draft, validation, and download. Checkpoint 250 and the Ollama path remain under Research comparison. They are not the production writer.

The API defaults to the same writer:

```powershell
host_finetune\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

`POST /generate` with `backend` `checkpoint250` or `ollama` still calls the historical path. `show_related_sources` does not insert passages into the Joint735 prompt.

Full end-to-end generation in this application was not run for this publication. The contract was checked against the EXP-006 generation settings and against unit tests that mock the model and the retriever.

### Hardware

Inference was measured on an RTX 5070 Ti with 16 GB, loading the 4-bit base and the LoRA. EXP-20261204-004 recorded peak allocated GPU memory under 6.0 GiB. Training used a 16 GiB startup gate on the same class of machine. The base weights and the Chroma directory are local and are not in Git.

### Data

Raw source files are not edited in place. Cleaned exports live under `data/cleaned/` for blog, LinkedIn, X, and YouTube. The fixed comparison set is `data/openai_ft/lemkin_gold_eval.jsonl`, 30 topics, sha256 `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`. It is a reused benchmark, not an untouched final test. The train-only dense index has 21,193 documents in `lemkin_train_only`. `train_26148` is absent. The historical 21,194 count is the earlier exit log.

### Training lineage

The production adapter is the end of this line. Earlier adapters stay in their experiment directories and are not substitutes.

- Relabel QLoRA, then the October multitask run that kept checkpoint 250.
- DPO pass 2, kept as an operational comparator in DEC-046 through DEC-051.
- Interleaved SFT under `experiments/EXP-20261202-002-interleaved-sft`.
- Joint735, DPO step 735 of that interleaved run. Directory hash above.

Pass 2 and interleaved step 3632 are not the production writer.

### Why retrieval and style conditioning were not required

Dense RAG, LightRAG, persona profiles, and style exemplars were tested because they might have grounded facts or moved the draft toward the author. On the Joint735 evidence they did not establish a grounding gain, and several of them lowered joint success.

The historical no-context panel and the later hybrid run are different contracts. They are shown together so the numbers stay visible. They are not a new production benchmark.

| Architecture | Blog semantic joint | LinkedIn semantic joint | X semantic joint |
|---|---:|---:|---:|
| Base 8B | 14/30 | 3/30 | 0/30 |
| DPO Pass 2 | 13/30 | 10/30 | 7/30 |
| Joint735 historical standalone | 19/30 | 17/30 | 23/30 |
| Joint735 Hybrid, EXP-006 | 12/30 | 13/30 | 26/30 |

The first three rows are the no-context arms on the independent panel. Semantic joint there is `semantic_joint.v1`. The hybrid row is EXP-20261204-006. Its blog arm added dense retrieval plus one style exemplar. Its LinkedIn and X arms used the corrected contract and no retrieved note. Corrected-contract context-free LinkedIn and X results exist. Corrected-contract context-free blog text was not regenerated. The 12/30 blog result is not a pure retrieval effect, and it is not the production recipe. Production disables retrieval and style injection for every medium, including blogs.

Matched historical retrieval subset, same prompts, historical single-BOS contract, no medium line:

| Medium | No context | Dense RAG |
|---|---:|---:|
| Blog semantic joint | 5/10 | 2/10 |
| LinkedIn semantic joint | 6/9 | 4/9 |
| X semantic joint | 7/9 | 7/9 |

Other measured values on that subset, from EXP-20261204-007. Lower style and perspective distances are closer to the 2026-12-01 train profiles. Evidence-word overlap is not factual grounding.

| Medium | Arm | Style | Perspective | Completion | Length | Evidence-word overlap | Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| Blog | no context | 0.687 | 0.582 | 6/10 | 10/10 | 15.9 | 56.4 s |
| Blog | dense | 0.835 | 0.684 | 7/10 | 10/10 | 10.9 | 50.7 s |
| LinkedIn | no context | 0.704 | 0.593 | 7/9 | 9/9 | 4.67 | 14.0 s |
| LinkedIn | dense | 0.720 | 0.795 | 5/9 | 9/9 | 1.89 | 10.8 s |
| X | no context | 0.678 | 0.937 | 8/9 | 9/9 | 1.11 | 2.0 s |
| X | dense | 0.758 | 1.006 | 9/9 | 9/9 | 0.56 | 1.4 s |

On the corrected-contract 90, historical context-free style was blog 0.682, LinkedIn 0.754, and X 0.702. The hybrid blog arm, which is not the production recipe, was style 0.735 and perspective 0.671, with completion 18/30. Corrected-contract LinkedIn and X without retrieval were style 0.793 and 0.707, perspective 0.740 and 0.829, completion 16/30 and 29/30. Generation latency was about 51.4 s, 12.8 s, and 1.8 s. Eighteen of 30 blog notes were off the requested story. Three of 30 blog posts conflicted with the note lead.

### Evaluation

Joint success in the tables above is the metric named in each row. `semantic_joint.v1` and `lexical_joint.v1` are different rules. The historical X result of 23/30 is semantic joint on taxonomy labels. The same historical tweets score 0/30 under the lexical rule. Opening-sentence prompts are a separate panel and are not pooled with the realistic 90.

The 30-topic gold file remains the older architecture-comparison set. It has known training-family exposure. It was not regenerated here.

### Findings and limitations

- Retrieval did not establish improved factual grounding. Dense RAG lowered blog and LinkedIn semantic joint on the matched subset and left X unchanged.
- Evidence-word overlap is not factual grounding. Overlap fell when the dense note was added.
- Retrieved-source relevance was inconsistent. Seven of nine LinkedIn notes in that subset were the same passage.
- Social evaluation panels had limited unique request diversity. LinkedIn has 8 wordings and X has 7 on the realistic panel described in EXP-20261204-007.
- Smaller-model findings did not reliably transfer to Joint735. The 3B factorial's blog LightRAG gain did not become a Joint735 result.
- The original opening-conditioned evaluation was not representative of normal user requests. It used opening sentences, a double beginning-of-sequence token, and lexical joint.
- Historical benchmark results are not untouched final-test results.
- Joint735 is the strongest observed overall usability-oriented model. It is not universally superior on every metric. Pass 2 remained closer on some blog style comparisons.
- Specific fact incorporation and hallucination remain limitations. Supplied figures are often missed, and drafts still introduce quantities that were not in the request.
- A shown source is a neighboring training passage. It is not proof that the draft used it. Opinion posts are not grounded posts.
- ARCH-INF-02, the held-out evaluation, was not run.

### Reproduce a recorded experiment

Each run lives in `experiments/EXP-*` with a `manifest.yaml`. Do not edit frozen raw outputs. A new run needs a new directory. Check the tree with:

```powershell
python -m project_pm check
python -m project_pm check-manifest experiments/EXP-YYYYMMDD-NNN-name/manifest.yaml
```

The campaign records, among others, the historical baseline and persona-conditioning runs, dense RAG and LightRAG, SFT and DPO, the interleaved Joint735 line, the 1B/3B proxy runs, the 96-architecture factorial, the context and termination ablations, the 34-configuration Joint735 inference search, the unified rescore, the hybrid 90-prompt benchmark, and the grounded-toggle retrospective. Reports and HTML dashboards stay in those directories. This publication did not add a generation experiment.

### Tests

Contract tests mock generation and retrieval. They do not load Joint735.

```powershell
host_finetune\.venv\Scripts\python.exe -m pytest tests/test_production_writer.py tests/test_ui.py tests/test_medium_guidance.py tests/test_completion_assessment.py -q
```

## Historical candidate: Model F

Model F is LightRAG retrieval plus the same Relabel QLoRA generator used by the earlier dense-RAG candidate. The official scored profile is **F-REL**: source-supported relationship lines added to source-grounded claims. A frozen 8-question pilot selected **F-SOURCE** and was not revised. A later 26-question development comparison recommended F-REL. The 120-prompt panel did not choose the arm.

```mermaid
flowchart LR
    topic[Topic] --> lightrag[LightRAG 1.5.7 hybrid query]
    lightrag --> claims[Accepted claims]
    lightrag --> rel[F-REL relationship lines]
    claims --> llama[Relabel QLoRA Llama 3.1 8B]
    rel --> llama
    llama --> draft[Blog LinkedIn X or talk]
```

The frozen snapshot records 27,797 nodes and 47,897 edges, from 2,713 completed documents out of 13,140 eligible. Embeddings and graph extraction use local Ollama (`nomic-embed-text`, `llama3.1:latest`). The generator context window is 2048 tokens. Graph queries use `num_ctx` 16384. Requested quantization is 4-bit. Development requirements target an RTX 5070 Ti, 16 GB. The official generation manifest does not store a GPU name.

F-SOURCE renders claims only. F-DESC adds derived entity descriptions. F-REL adds relationship lines whose endpoints and predicate words occur in a retrieved passage. Descriptions are not treated as source spans.

### Install

Python 3.11. The judge process recorded 3.11.9.

```powershell
py -3.11 -m venv host_finetune\.venv
host_finetune\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install "torch>=2.10.0,<2.11.0" "torchvision>=0.25.0,<0.26.0" --index-url https://download.pytorch.org/whl/cu128
pip install -r host_finetune\requirements.txt
pip install -r host_finetune\requirements-lightrag.txt
ollama pull nomic-embed-text
ollama pull llama3.1
ollama pull qwen2.5:14b
```

`config/model_f.example.json` lists project-relative paths. The runners do not load that file. Set `OLLAMA_BASE` only when Ollama is not on `http://127.0.0.1:11434`.

### Data and model dependencies

Not in Git, and required to regenerate:

| Dependency | Identity |
|---|---|
| Graph snapshot | `artifacts/lightrag/model_f/storage_expand_v1_snapshot` |
| Adapter | `host_finetune/output/lemkin_lora_relabel` |
| Base model | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` |
| Gold topics | `data/openai_ft/lemkin_gold_eval.jsonl` (this file is tracked) |

Zip hashes and the verify command are in [the teammate handoff](docs/teammate_handoff.md). Re-indexing does not reproduce the snapshot.

### Inference

Needs the snapshot, the adapter, a CUDA machine, and Ollama. Writes a new experiment directory. Do not point `--out` at the official directory.

```powershell
python -m host_finetune.model_f_experiment unified-plan --profile F-REL --snapshot artifacts/lightrag/model_f/storage_expand_v1_snapshot --out experiments/EXP-YYYYMMDD-NNN-model-f-rerun
python -m host_finetune.model_f_experiment unified-run --profile F-REL --snapshot artifacts/lightrag/model_f/storage_expand_v1_snapshot --out experiments/EXP-YYYYMMDD-NNN-model-f-rerun
```

### Evaluation

Scores drafts already on disk. Needs `qwen2.5:14b`. Does not regenerate.

```powershell
python -m host_finetune.model_f_experiment unified-judge --profile F-REL --out experiments/EXP-20261102-001-model-f-unified-panel
```

The saved judge run is already complete. Run that command only to rescore. Generation SHA-256 `6ed2af4f47c3f592aa833c643dc6354956b0ea7f96b7634b98a902b2a746724c`. Eligible drafts 67/120. Eligible writing quality 3.2662. Persona utility is null. 52/120 drafts failed the deterministic unsupported-number check. Judge scores are not factual reliability. Tables: [results](docs/model_f_results.md).

### Reproducibility constraints

- Official experiment: `experiments/EXP-20261102-001-model-f-unified-panel`.
- Seed base 42. Per cell: `42 + gold_index * 4 + medium_index`.
- Gold SHA-256 `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`.
- Judge git commit `31b27c03eb04faf88f00a7c7930c3e9f5a32e7ed`, dirty worktree, Python 3.11.9.
- The raw experiment directory, graph, and adapter stay off Git. Shareable JSON is `results/model-f-handoff-v1/`.
- Do not describe historical workbook numbers as this panel.

Longer notes: [architecture](docs/model_f_architecture.md), [experiments](docs/model_f_experiments.md), [handoff](docs/teammate_handoff.md).

## Prior candidate: Relabel plus dense RAG

The section below is the earlier deployment candidate. It is not Model F. Model F does not read the Chroma collection described here.

The deployment candidate is **Relabel QLoRA + Factual Dense RAG v1 + atomic evidence extraction**. RAG is deployed because it grounds verifiable claims. It does not improve Blog Voice or Writing Quality, and it slightly lowers Persona Utility. Those limits are part of the decision. See [deployment handoff](docs/deployment/DEPLOYMENT_HANDOFF.md) and [artifact locations](docs/deployment/ARTIFACTS.md).

`docs/project_state.md` is a 2026-10-04 audit. It is not the deployment description.

## Historical candidate: Relabel plus dense RAG architecture

```
user topic
  -> nomic-embed-text (Ollama, CPU)
  -> Chroma collection lemkin_train_only (cosine, top 4)
  -> atomic evidence extraction (same 4-bit Llama, Relabel adapter off)
  -> deterministic evidence validation
  -> Relabel QLoRA at trained scale 1.0
  -> generated blog, LinkedIn, X, or talk
```

Raw retrieved prose is not inserted into the final generation prompt. The generator sees accepted claim text only. Support spans stay in provenance.

Retrieval uses the topic string only. There is no medium filter and no reranker. One topic is retrieved once and reused across the four media. Expected facts from the gold file are never placed in the prompt.

Numeric mismatches are recorded and do not block the draft. A source-copy span of 12 or more words may trigger one retry. Post-generation repair is not on this path.

## Frozen RAG

| Setting | Value |
|---|---|
| Collection | `lemkin_train_only` |
| Documents | 21,193 |
| Split | every document is `split=train` |
| Excluded leakage row | `train_26148` is absent |
| Embedding model | `nomic-embed-text` |
| Distance | cosine |
| Query | topic text only |
| `retrieval_k` | 4 |
| Medium filter | off |
| Reranker | none |
| Persist directory | `host_finetune/output/chroma_lemkin_train_only` |

This is not the older 21,194-document build, and it is not the Compose collection `lemkin_content`.

## Working model

Relabel QLoRA, loaded at trained scale 1.0.

- Base: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`
- Adapter directory: `host_finetune/output/lemkin_lora_relabel`
- LoRA rank 16, alpha 32
- Generation length budget: blog 768, LinkedIn 320, X 160, talk 768
- Sampling: temperature 0.7, top-p 0.9, repetition penalty 1.15, seed base 42

The inference entry point is `host_finetune.compare_adapters`. Streamlit and `generate.py` still target the older Compose collection and an Ollama generator. They are not this deployment path.

## Local services and dependencies

Inference needs:

- Python 3.11 and the host fine-tune environment in `host_finetune/requirements.txt`
- NVIDIA GPU, 4-bit Llama 3.1 8B (developed on an RTX 5070 Ti, 16 GB)
- [Ollama](https://ollama.com) running locally, with `nomic-embed-text` pulled
- The Relabel adapter directory and the Chroma persist directory on disk

Those model and index files are not in Git. Paths, sizes, and copy-or-rebuild notes are in [ARTIFACTS.md](docs/deployment/ARTIFACTS.md).

Evaluation of a saved run also needs Ollama model `qwen2.5:14b`. That judge is not the generator.

## Setup

```powershell
py -3.11 -m venv host_finetune\.venv
host_finetune\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install "torch>=2.10.0,<2.11.0" "torchvision>=0.25.0,<0.26.0" --index-url https://download.pytorch.org/whl/cu128
pip install -r host_finetune\requirements.txt
ollama pull nomic-embed-text
```

Optional environment file, with placeholders only:

```powershell
copy .env.example .env
```

Inference reads these variables when they are set. Unset, the batch command below is unchanged.

| Variable | Role |
|---|---|
| `RELABEL_ADAPTER_PATH` | Relabel adapter directory. Used when `--adapters` is omitted. |
| `CHROMA_PERSIST_DIR` | Train-only Chroma directory. |
| `OLLAMA_BASE` | Ollama host. Default `http://localhost:11434`. |
| `OLLAMA_EMBED_MODEL` | Embedding model for index builds. Default `nomic-embed-text`. |
| `EXPERIMENT_OUT_DIR` | Default output directory for `compare_adapters`. |

Do not set `CHROMA_COLLECTION_NAME` to steer this path. That variable belongs to the older `lemkin_content` rebuild. This path defaults to `lemkin_train_only` and refuses `lemkin_content`.

## Run inference

From the repository root, with the host venv active and Ollama running:

```powershell
python -m host_finetune.compare_adapters --adapters relabel=host_finetune/output/lemkin_lora_relabel --retrieval --skip-score --out-dir experiments/EXP-YYYYMMDD-NNN-name
```

`--retrieval` turns on the frozen factual path. `--skip-score` writes drafts and does not call the judge. The gold topic file is `data/openai_ft/lemkin_gold_eval.jsonl` (30 topics, 120 drafts when all four media are generated).

`--topic-ids gold_009,gold_015` regenerates named topics and keeps each topic's original seed index. The command refuses to overwrite an existing `raw/relabel.jsonl` during a targeted run. Use a new `--out-dir`.

This command loads the GPU model. It is the generation entry point, not a long-running API.

## Evaluate an existing experiment

Scoring does not train or regenerate. It requires `qwen2.5:14b` in Ollama. The saved final run is already scored. Run this only to rescore that frozen file:

```powershell
python -m host_finetune.score_saved_experiment --traces experiments/EXP-20261005-003-relabel-rag-final/raw/relabel.jsonl --out-dir experiments/EXP-20261005-003-relabel-rag-final
```

The scorer refuses a trace file whose SHA-256 is not `266507aca9effe008596ca64dc199d2e0de32bafbd7a9765d738adb1d34ec550`.

## Where artifacts live

| Artifact | Path | In Git |
|---|---|---|
| Relabel adapter | `host_finetune/output/lemkin_lora_relabel` | no |
| Train-only Chroma | `host_finetune/output/chroma_lemkin_train_only` | no |
| 4-bit base model | Hugging Face cache for `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` | no |
| `nomic-embed-text` | Ollama local model store | no |
| Final 120 drafts and scores | `experiments/EXP-20261005-003-relabel-rag-final` | yes |

## Known limitations

- Unsupported numeric details can still be generated. On the final run, 60 of 120 drafts have an unsupported-number diagnostic. That diagnostic does not reject the draft.
- RAG improves grounding of verifiable claims. It does not improve Blog Voice or Writing Quality, and Persona Utility is slightly lower than retrieval-off Relabel.
- Source copying is monitored. Two of 120 final drafts are flagged. The gate can retry once.
- Some outputs stop because they hit the generation budget. The final run has 103 EOS stops and 17 length stops.
- Eligible-draft counts are lower with RAG (72/120) than without it (77/120). Fourteen RAG drafts fail the grounding gate.

## Final evaluation

Registered run: `experiments/EXP-20261005-003-relabel-rag-final`.

Generation file: `raw/relabel.jsonl`, 120 drafts, 30 topics, 30 of each medium. SHA-256 `266507aca9effe008596ca64dc199d2e0de32bafbd7a9765d738adb1d34ec550`. The first pass saved 104 drafts. Four topics were recovered without regenerating those 104. The merged file is the scored file.

Judge: blinded `qwen2.5:14b`, temperature 0. Schema `unified_eval.v1`. Blog Voice is a style distance. Lower is closer to the held-out Lemkin blog profile. It is not an authorship proof.

| | Relabel, no RAG | Relabel + RAG |
|---|---:|---:|
| Eligible drafts | 77/120 | 72/120 |
| Eligible Blog Voice | 0.7119 | 0.7765 |
| Writing Quality | 3.1537 | 3.0602 |
| Stance | 0.9583 | 0.9906 |
| Task | 0.7160 | 0.7157 |
| Persona Utility | 0.705 on 23 eligible blogs | 0.6878 on 19 eligible blogs |

RAG grounding on the retrieved-evidence run: 600 claims examined, 498 verifiable, 495 supported, 1 unsupported, 2 contradicted. Pooled support rate 0.994.

The selector ranks retrieval-off first because Blog Voice is the first ranking key. Relabel + RAG is still the deployment candidate because grounded claims are a required system property.

## Tests

Unit tests for the deployment path do not load weights:

```powershell
python -m pytest tests/test_compare_prompts.py tests/test_evidence_capsule.py tests/test_numeric_grounding.py tests/test_rag_source_copying.py tests/test_train_only_index.py tests/test_grounding_repair.py tests/test_generation_diagnostics.py -q
```

## Older Compose application

`docker-compose.yml` still defines Airflow, Spark, MinIO, a Chroma server, and Streamlit. That stack loads collection `lemkin_content` and generates with an Ollama model. It is an earlier application. It is not the Relabel adapter, not `lemkin_train_only`, and not the atomic-evidence prompt.

Do not treat a Streamlit reply from that stack as output from Joint735. The production Streamlit path is the Joint735 writer described above. The Compose stack remains an earlier application.
