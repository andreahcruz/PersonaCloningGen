# Architecture gaps

Audit date: 2026-11-14. Priority is what changes a research claim or the standalone model. A gap that only adds a newer method is listed and then left low.

The derived M0–M6 ladder is not the implemented system. The scored ladder is Base, a dense-retrieval stand-in named PersonaRAG, Relabel with retrieval off, Relabel plus train-only dense retrieval, and LightRAG F-REL on the October adapter. Checkpoint 250 is a newer standalone adapter and is outside that panel.

## Gap matrix

| Research concept | Supporting paper and page | Current implementation | Evidence from our experiments | Missing piece | Expected benefit | Difficulty | Cost | Priority | Action |
|---|---|---|---|---|---|---|---|---|---|
| Align the supervised end with the requested span | InstructGPT, PDF p. 1, demonstrations of the desired behavior. Our own October label repair is the direct evidence. | October relabel, EXP-20261003-004/005 | Early stop 0.650 to 0.550. Eligible completion 0.367 to 0.658 | None for the 512-token file. Openings in the November plan still end at an interior boundary by design | Already captured for short slices | Done | Spent | Keep | Do not reopen the October file |
| QLoRA on all linear layers | Dettmers et al., PDF pp. 6 and 22 | `host_finetune/config.py` rank 16, seven projections, NF4 | October and November runs train and reload | No style ablation of rank or targets | Low. Their Alpaca curve says rank is not the lever once all layers are adapted | Low | Another full run | Low | Do not tune rank next |
| Separate document style from format instruction | StyleAdaptedLM, PDF pp. 3 and 6. CharacterBot schedule, PDF pp. 4–5, without APR | One joint token-mean run. Articles are 68.6 percent of tokens | Sqrt reweight, topic-free prompts, and auxiliary deletion did not replace checkpoint 250 | A second stage with its own steps per format | Best chance to keep long articles and recover task adherence | Medium | About one 250–300 step session | High | The proposed experiment in the roadmap |
| Third-person authorial reframing | CharacterBot APR, PDF pp. 4 and 18 | Not implemented | None | Would require synthetic paraphrases | Their style score moved. Their example becomes "Lu Xun discusses" | Medium | GPT generation plus a training run | Low | Do not build. It fights first-person voice |
| Task-specific LoRA factors | CharLoRA, PDF pp. 5–8 | One shared LoRA | Not tested. Sqrt loss is not this | New adapter code and a merge rule | Modest on their Chinese benchmark | High | New implementation plus a run | Low | Leave until a two-stage SFT has been measured |
| Preference optimization | Llama 3, PDF pp. 2 and 16. ASTRAPOP, PDF pp. 2–8 | Not implemented. DEC-007 bars human voice preference | None | Chosen/rejected Lemkin pairs, or a new automatic reward | Unsupported until the pairs exist | High | Reward model plus a second training stage | Low | Defer |
| Full-document supervision | Llama 3, PDF p. 24, short-only SFT regresses long context. Lost in the Middle, PDF pp. 1–2, ends are usable positions | Checkpoint 250, context cap 16,384, articles kept whole | Article words about +910 versus relabel. Early EOS 0.25 versus 0.75 | Long-document validation. 723 blog tails are cleaned file endings, not proved rhetorical conclusions | Protects the gain we have | Low for a validation slice | CPU read of the frozen validation split | High as a control | Add the slice inside the next run's manifest. Do not change the rubric |
| Name masking to reduce memorization | StyleTunedLM, PDF pp. 2 and 12 | Not implemented | EchoSign articles are 6.2 percent of tokens and are authentic | A loss mask over names | Can reduce a tell and also delete characteristic content | Medium | One ablation | Low | Diagnostic only, after the curriculum |
| Style-embedding retrieval | RAGs to Style, PDF p. 4, Table 1 | Not implemented. Dense retrieval is topical `nomic-embed-text` | Relabel plus RAG did not win style against Relabel off on the 120-draft panel | A style index and a matched ablation | Their gain over BM25 is about 0.003 ROUGE-1, and one ROUGE-L cell ties | Medium | Index build plus a panel | Low | Do not build for the standalone model |
| Domain RAG finetuning | RAFT, PDF pp. 4–8 | Not implemented | Retrieval is inference-only | Training rows that contain gold passages and distractors | A later hybrid claim. It would change the standalone model if mixed in now | High | A new dataset and a run | Medium, later | Sequence it after the standalone candidate |
| Typed ontology retrieval | DEC-010 and DEC-013. No OG-RAG paper is in the local folder | `ontology_contract.py` only. Zero admitted claims | Model F is graph retrieval with a string check, not an ontology | Human admission, extraction, a store, and a retriever | Required if the project claims an ontology arm | High | A multi-week build, not a training run | High for the project claim, not for the next finetune | Finish or explicitly drop M3 before calling the comparison complete |
| Graph coverage | LightRAG paper, PDF p. 7, win rates on their four datasets | 2,713 of 13,140 eligible documents inserted | F-REL style edge versus Relabel off includes zero on the topic-cluster interval. 52/120 drafts have an unchecked quantity | The rest of the eligible corpus, in a new experiment | Unknown. The current graph is a partial system | High | Re-index, do not edit the frozen snapshot | Medium | Report the coverage limit. Do not rebuild inside the frozen directory |
| Prompt-only persona arm | Hu and Collier, PDF pp. 1–2, persona prompts are a small effect. Wang et al. on implicit style, PDF p. 1 | Demo persona paragraph. No scored prompting-only arm for checkpoint 250 | The 120-draft "PersonaRAG" row is base plus dense retrieval | One retrieval-off structured prompt on the same generator and rubric | Needed so M1 is a real baseline | Low | One generation panel, not training | High for the comparison | Run it when the standalone candidate is frozen, on the existing 30-topic file |
| Demo path | None. This is an implementation gap | `backend/main.py` and `generate.py` use `lemkin_content` and no adapter | The scored systems are not what the UI calls | A route that names the architecture | Demo credit, not a scientific result | Medium | Integration | High for the deliverable, after the model choice | Connect the UI to the chosen system and say which one it is |
| Repeated-prompt uncertainty | October policy already requires source-family clusters | EXP-20261112-001 records `n_clusters: 24` | Six copies of one X prompt and one LinkedIn prompt | The comparison already happened | The mean style win is not a typical-cell win. Median style gap is −0.009 | None | None | High as interpretation | Report mean, median, and the repeated cells. Do not rescore |
| Writing quality on the November adapters | G-Eval and MT-Bench are in the corpus. The October writing judge already exists | Calibration failed on EXP-20261112-001. Injection transport is not calibrated | Writing and persona utility are empty for checkpoint 250 | A passed run of the existing judge, or an explicit statement that writing is unscored | Stops a composite score from being invented | Low if the existing calibration is reused | Judge calls only | Medium | Do not redesign. Leave writing null until the existing gate passes |
| Gold-file exposure | Not a paper gap. TASK-002 | 184 gold-family train rows in the October selection | DEC-012 keeps the file as a benchmark-specific comparison | An optional later question set | Independent generalization. The decision says this does not block the comparison | High | New questions and a panel | Low as a blocker | Keep reporting the limit |
| Author versus guest text | CharacterBot assumes a single author's essays | Metadata rules plus a user-attested blog policy. 54 records withheld. Five ontology candidates pending | Quote-heavy and collaborative items are excluded from the repaired pool | Human admission for the remaining uncertain blogs | Less contamination of the voice | Medium | Review time | Medium | Do not relabel uncertain blogs into the next run |

## By the areas in the request

### A. Fine-tuning methodology

The implemented objective is supervised token-mean QLoRA. Continued pretraining, curriculum stages, CharLoRA, DPO, ORPO, and SimPO are absent. Square-root loss was the one alternative objective, and it lost on the persona comparison. The missing method with support is a second stage, not a new loss formula.

### B. Training data and author representation

Complete articles are used. Most eligible blogs appear once as a full article. Short posts are a small fraction of the loss. EchoSign is concentrated in real articles. Blog authorship for byline-free posts is attested rather than classified. Transcripts were dropped from the October train file and are not the November article set. The data gap is the mixture and the interior end-of-turn on openings, not a shortage of long documents.

### C. Topic and format conditioning

November instructions are topic-conditioned except in the rejected topic-free run. The social failure appears when the prompt is generic. Format is a task label, and token-mean does not give the short formats a real share of the gradient. There is no format-specific adapter.

### D. Long-context learning

Feasibility runs showed that 13,494 tokens can take a few optimizer steps under a 16,384 cap (EXP-20261110-009). That is not corpus training. Checkpoint 250 is the corpus run. Its validation set cannot see a long ending. Lost-in-the-middle is an inference warning for RAG prompts, not a reason to cut training documents.

### E. Persona knowledge versus writing style

The project says it wants style, perspective, and format, and it wants facts to be retrievable later. The standalone model is learning both, because the articles contain the anecdotes. StyleTunedLM predicts that. Masking names would test it and would also remove authorial content. The cleaner test is whether stage 2 can follow a topic while stage 1 keeps the articles.

### F. RAG and ontology

Dense train-only retrieval exists and was measured with the October adapter. LightRAG exists, partially indexed, and was measured with the same adapter. The ontology does not exist beyond contracts. The name PersonaRAG in the 120-draft table is base Llama plus the train-only index. `persona_pipeline` is a third system and was not that row. Style retrieval, as tested in the local workshop paper, is a very small ROUGE gain on Flan-T5.

### G. Experimental controls

October held the optimizer fixed and changed the labels. That comparison is interpretable. November's later runs each changed one thing and failed against checkpoint 250. Those negatives are useful. The 24-prompt decision is less interpretable than it looks, because the overall style mean is pulled by repeated short prompts and the median is about zero. Validation loss is on 16 short rows and was correctly not used as the writing decision. It also cannot decide whether article learning has plateaued.

### H. Reproducibility and deliverables

Registered manifests exist for the November runs. The October supervised-token count does not. The demo does not serve the measured model. Model F's graph and the relabel adapter are not in Git. F-SOURCE and F-DESC panels are unregistered. Persona utility for Model F is null. Eligible and all-draft writing numbers are both required in the report, and the executive summary already says so. The research PDFs are inventoried and mostly unread by the 2026-10-03 index. This audit reads the decision-changing subset and records the rest as unread.

## What is required for a defensible comparison

The project can defend five systems without new training:

1. Base Llama 3.1 8B Instruct, retrieval off.
2. The same base with a structured persona prompt, retrieval off. This arm is the one that is still missing.
3. Base plus train-only dense retrieval. This already exists and should be described as dense retrieval, not as PersonaRAG-the-paper.
4. October relabel, retrieval off, and October relabel plus dense retrieval.
5. October relabel plus F-REL, with the 2,713-of-13,140 coverage stated.

A sixth system, checkpoint 250 with retrieval off, is a new standalone model and is not yet on the 30-topic file. Putting it on that file is an evaluation, not a training run. It is required before the report claims that the November model replaces Relabel. It is not required to keep checkpoint 250 as the research adapter on the 24-prompt evidence, provided the repeated-prompt limit is written next to the mean.

Ontology is required only if the report claims an ontology model. The contracts do not meet that claim. The honest statement is that ontology retrieval is specified and not built.

Hybrid checkpoint-250 plus retrieval is a later arm. Training it with RAFT before the standalone comparison exists would confound the two contributions.
