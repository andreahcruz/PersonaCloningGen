# Method registry

Checked 2026-11-23. The held-out baseline in `EXP-20261121-008` is historical evidence: pooled style 1.858 base and 0.760 checkpoint 250; paired style −1.098, interval [−1.254, −0.944]; paired perspective −0.156, interval [−0.261, −0.050]. Topic coverage did not show a pooled loss. The 32-topic test is not a development set. Checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, is the reference adapter. It is not treated as optimal.

Statuses: 1 not started. 2 prerequisites in preparation. 3 implementation in progress. 4 validated implementation. 5 pilot executed. 6 confirmed result. 7 blocked, with a remediation plan. 8 complete and archived.

No method below is status 4 or 6. M-EDITORS is status 8: the adapted training experiment and random-subspace ablation are complete, and checkpoint 250 stays selected. A related run is not a faithful reproduction.

## Style training

| ID | Local source | Mechanism verified this pass | Status |
|---|---|---|---|
| M-PANZA | `research_campaign/papers/panza-nicolicioiu26a.pdf`. Nicolicioiu et al., PMLR v328. LoRA or RoSA on reverse-instruction email pairs, plus optional training-time RAG. | Not implemented. | 7. The paper is local. A blog corpus is not an email archive. |
| M-LONGFORM | `longform-2024.findings-emnlp.414.pdf`. Köksal et al. An LLM writes an instruction that should regenerate a human document. | `EXP-20261122-005` trained article-derived instructions on 1,658 documents. Neither that arm nor the matched title arm passed the development rule. `EXP-20261122-007` is a title-only plan at inference, not this method. | 5 as an adapted continuation. Not a confirmed LongForm result. |
| M-STYLEADAPTED | `[067]` Ramu, Saxena, Meghanath, Sankar, Basu. First page: style adapters on a base model over an unstructured corpus, then merged with a separate instruction model. | `EXP-20261122-008` trains the identifier and applies the delta. `EXP-20261123-001` then names `[[Jason Lemkin]]` at inference. The instruction change does not move full style. Raw prefix continuation is closer and remains farther than checkpoint 250. | 5. Model-adapted. The instruction negative stands. Continuation is a separate task and is not a promotion. |
| M-TINYSTYLER | `[082]` Horvitz et al. Official weights: `tinystyler/tinystyler`. Base `google/t5-v1_1-large`, projection 768 to 1024, Wegmann STYLE embeddings. | `EXP-20261125-003` fine-tuned the official checkpoint for 60 steps. Six-passage style is 2.555, against 1.634 for the unmodified official checkpoint. | 5 as an author-specific adaptation. Style did not improve. Not a deployment. |
| M-EDITORS | `editors-2611.20846.pdf`. Diagnostic LoRA on style-neutral statements, then a style LoRA with activation deflation. | `EXP-20261123-009` completed the random-subspace ablation. EDITORS minus random full style −0.014, interval [−0.084, +0.060]. Random minus ordinary style −0.182, interval [−0.269, −0.096]. Opening intervals favor the learned basis. | 8. Completed adapted experiment and ablation. Not a claim of a unique full-draft advantage, and not a promotion. |
| M-CHARACTERBOT | `[005]` Wang, Zhang, Agrawal, Gao, Song, Chen. Filename says Li. arXiv line was not on the extracted first page. Abstract: essay pretraining plus MCQ, generative QA, and style transfer on Lu Xun. | Not implemented. | 2. The PDF is local. Read section 4 before training. |
| M-CHARLORA | Same PDF. Abstract: one general style expert collaborates with task-specific experts. Figure 2 names the modules. | The section 4.3 composition check passed in `research_campaign/code/charlora.py`. No adapter was trained. | 2. Training waits on a speaker-checked APR set. One ordinary LoRA is not this method. |
| M-APR | Same PDF. Figure 2 and the paraphrase prompt: third-person reframing with explicit “Lu Xun believed” attribution. | `EXP-20261122-006` paraphrased 8 train articles with the English prompt. No adapter was trained. | 5 as an attribution sample. The Lemkin-mention counter rejects the HappyFox guest row, which keeps Shalin Jain. Not a speaker review and not CharLoRA. |
| M-AUTHORMIX | `authormix-2603.23069.pdf`. Ten Gutenberg author LoRAs, then signed layer-wise mixing. | `EXP-20261125-009` trained Twain and Austen adapters and a signed layer mix. On four short paraphrases the base style is 2.824 and the learned mix is 3.501. | 5. Two-author adaptation. Not the ten-author reward. |

## Steering and personalization

| ID | Local source | Mechanism verified this pass | Status |
|---|---|---|---|
| M-STYLEVECTOR | `[064]` and `stylevector-2025.acl-long.353.pdf`. Mean last-token difference, unnormalized, added on generated tokens. | `EXP-20261120-003`. Core mechanism matches. Pairs also change content. No checkpoint candidate advanced. | 5. Keep that negative screen. Do not rerun the same four candidates. |
| M-KONEN | `konen-2024.findings-eacl.52.pdf`. Equation 5, last-token class means, MLP addition. | `EXP-20261122-003`. Lambda 1.0 on layers 18–20 collapsed both models. Lambda 0 matched the unsteered decode. | 5. Next run is layer 20 at lambda 0.25. Do not replace this result. |
| M-GLASS | No PDF. arXiv query `GLASS` returned unrelated titles. | None. | 7. Accessibility failure. Do not substitute those titles. |
| M-DSPA | `dspa-2603.21461.pdf`. Prompt-conditional SAE steering. Exact title match. | Not implemented. | 7. The paper is local. This Llama has no SAE. |
| M-PPLUG | `[027]` Liu et al. First page: a user embedder over all history, attached to the input. The LLM is not fine-tuned. LaMP is their benchmark. | Not implemented. Retrieved text is not this embedder. | 2. Need their embedder architecture and a history split that excludes the prompt’s own article. |

## Retrieval

| ID | Local source | Mechanism verified this pass | Status |
|---|---|---|---|
| M-RAGS-STYLE | `rags-to-style-2024.personalize-1.11.pdf`. Rank documents by cosine to the mean Wegmann embedding. The paper also fine-tunes Flan-T5. | `EXP-20261122-001`. Checkpoint-250 ranking only. Centroid k=1 is `blog:2724` for every title. BM25 returned 11 other documents. Neither arm was promoted. | 5. Not a Flan-T5 reproduction. |
| M-PERSONARAG | `[044]` Zerhoudi and Granitzer. First page: user-centric agents adapt retrieval and generation from interactions. QA datasets. | `persona_pipeline/jobs/persona_rag.py` is a vocabulary rerank. It is not this paper. | 1. Read the agent loop before writing a pilot. |
| M-RAFT | `[091]` Zhang et al. Question, golden document, distractors, and a quote-marked answer. A fraction of rows omit the golden document. | `EXP-20261125-005` is the sentence pilot. `EXP-20261125-008` applies that adapter to four development titles. Style is 1.322 with notes, against 0.604 for checkpoint 250 without notes. | 5. Evidence overlap is not factual correctness, and the title application is farther on style. |
| M-DENSE | `[008]` Lewis et al. and `[014]` Karpukhin et al. are in the library. This pass did not re-read them. | Train-only dense retrieval on checkpoint 250, `EXP-20261114-004`: style moved away. Claim support was high. | 5 for that dense arm. A valid style result for that arm, not a rejection of every retriever. |
| M-LIGHTRAG | `[113]` Guo et al. First page: graph retrieval with local and global queries. | Official profile is F-REL on the October relabel adapter. The expansion store is partial. It has not been crossed with checkpoint 250. | 5 for F-REL on the older adapter. Not a checkpoint-250 result. |
| M-ONTOLOGY | No ontology-RAG method PDF. `[117]` only cites OG-RAG inside a survey list. Project ontology work is `docs/architecture/ONTOLOGY_PLAN.md` and ONT-01. | Contracts exist. No admitted documents and no retrieval. | 2. Finish human admission before any ontology retrieval pilot. A graph is not an ontology. |

## Generation and refinement

| ID | Local source | Mechanism verified this pass | Status |
|---|---|---|---|
| M-LOGIC | No PDF. arXiv query `LOGIC` returned logic-programming titles. | None. | 7. Accessibility failure. A planning step is not LOGIC. |
| M-PERFINE | No PDF. The PerFine query returned arXiv:2510.24469, which is a different title and was not used. | None. | 7. Accessibility failure. |
| M-ELICIT | `eliciting-2606.05716.pdf`. A decoder turns a style vector into a natural-language prompt. | Not implemented. | 2. The paper is local. The decoder and the 1,010-feature inventory are not. |
| M-CHEN-PROMPT | `[059]` Chen and Moscholios, arXiv:2410.03848v1. Task 2 is a standard prompt, a chain-of-thought plan, and a four-prompt tree-of-thoughts procedure. | Strings live in Figure 1, Table IV, and the appendix. Those objects are absent from the deposited v1 files. | 7. Blocked on the missing strings. No drafts were generated. |
| M-ZEROSTYLUS | `[046]` Wu and Deng. ZeroStylus: sentence and paragraph templates, no fine-tuning. Their reported scores are 6.90 versus 6.70 on their own scale. | Not implemented. | 2. Extract the template procedure before a pilot. |
| M-CPE-RL | `critique-post-edit-2510.18849.pdf`. A generative reward model critiques, and the policy revises its own output under RL. | `EXP-20261125-010` ran one hybrid step and one refreshed rollout with a prompted Llama critic. Hybrid grad norm 13.31, refresh grad norm 33.67. The released Qwen2.5-14B GRM was not loaded. | 5. Adapted single-GPU pilot. Not the official GRM and not the distributed trainer. |
| M-ASTRA | `[081]` Liu, Agarwal, and May. Two-stage SFT then policy optimization for meaning-preserving authorship transfer. | `EXP-20261125-006` used the toward-only length penalty after the full reward preferred fragments. DPO `98eafe63` matches SFT `16ef5168` on 16 greedy transfers. Style 3.318 versus the paraphrase 3.756. | 5. Adapted. Not LUAR, and not a promotion. |
| M-DPO | Authentic-article DPO. Chosen text is the train article. Rejected text is a generated answer to the same title. Reference policy is frozen checkpoint 250. | `EXP-20261124-001` 12-pair base-rejection DPO is closer than checkpoint 250 on the development screen. `EXP-20261125-001` checkpoint-rejection DPO does not reproduce it. `EXP-20261125-002` holds 24 steps and uses 32 pairs; perspective is farther than the 12-pair adapter. | 5. Exploratory. No untouched validation panel. Not a promotion. |

## Other local papers kept on the list

| ID | Local source | Why it stays | Status |
|---|---|---|---|
| M-LIU-PEFT | `[039]` Liu, Diddee, and Ippolito, arXiv:2409.04574. Next-token LoRA, with person-name labels set to −100. | `EXP-20261125-012`. Masked adapter `13dfb5d3`, ordinary `45a40d43`. On 128-token drafts both are near style 2.73, farther than checkpoint 250 at 1.062. | 5. Adapted. spaCy and the LIMA merge were not used. |
| M-PATEL | `[076]` Patel et al., arXiv:2305.12696. Prompted style attributes distilled by MSE. | `EXP-20261125-013` prompted six targeted features and fit a linear head. The three prompts produced different text. | 5. Adapted. EncT5 and GPT-3 were not used. |
| M-MIRALLES | `[051]` Miralles-González et al. OSST log-probability style transferability. | `EXP-20261125-014`. nOSST-ZS is −0.012 for two Lemkin sentences, −0.715 for Lemkin to Twain, and +0.105 for a paraphrase. | 5. The score was computed. It is not a generator. |

## Added from WNUT 2026

Popp, Liu, Sinhamahapatra, and Niehues, anthology `2026.wnut-1.17` and arXiv:2610.03163v1. This paper was not in the 31-row registry. It proposes three methods. None is implemented.

| ID | Mechanism | Status |
|---|---|---|
| M-PREDICT-STEER | A network predicts a steering vector from a few author examples. | 5. `EXP-20261125-015`. Gradient 6.75. Cosine with the manual vector −0.011. |
| M-PREDICT-LORA | A hypernetwork predicts LoRA weights from the same embedding. | 5. Gradient 3.53. Direct LoRA `70b8a86a` did not change the 48-token greedy draft. |
| M-CONTRAST-ABSTRACT | Contrast an author’s abstracts with style-neutral generations of the same content. | 5. Content overlap 0.278–0.538. Full-strength matched steering emitted an empty draft. |

Thirty-four registry rows. Zero are exact reproductions of a paper’s original model and dataset. Two adapted pilots now have measurements: RAGs ranking and Konen lambda 1.0. The StyleVector screen remains a measured configuration, not a paper reproduction.
