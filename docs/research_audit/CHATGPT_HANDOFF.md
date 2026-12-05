# Handoff for an independent review

Date: 2026-11-14. Repository checkout `codex/ft-mtask-01`, commit `2793adef040fa4461931ecd5c5ceb32bf390fc6e`, dirty worktree. This audit did not train, generate, rescore, or edit experiments, source PDFs, or the research index. The new files are under `docs/research_audit/`.

Please challenge the recommendations. The standard is whether the cited PDF page and the cited experiment file actually support the decision. Do not treat a newer method as better. Do not propose a new evaluator.

## The decision this review is for

The next investment is either one more standalone fine-tune or a stop, followed by the missing architecture comparisons. The retained adapter today is token-mean checkpoint 250, not the October relabel adapter and not the demo.

## What the system is

Standalone target: Llama 3.1 8B Instruct, QLoRA, author Jason Lemkin. User topic plus a format (X, LinkedIn, or a full blog) goes in. The model writes. Factual RAG, ontology retrieval, and calls to action are later. The user wants authentic long documents and their endings preserved, and wants generalization rather than a memorized anecdote.

Code that actually runs:

- Trainer defaults: `host_finetune/config.py` lines 87–104 and `host_finetune/finetune.py` line 479. Model `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, max length 512 unless overridden, LoRA rank 16, alpha 32, seven projections, assistant-only loss.
- November loss: `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/config/worker.py` lines 205–209. Token mean over the supervised tokens in the 16-example window.
- Demo: `generate.py` line 34 defaults to Chroma `lemkin_content`. `backend/main.py` `generate` calls that path. No LoRA. No LightRAG.
- Ontology: `host_finetune/ontology_contract.py` `retrievable_assertions` at line 785. No caller in generation. Zero admitted claims.
- Official graph: LightRAG 1.5.7, profile F-REL, 2,713 of 13,140 eligible documents, 27,797 nodes, 47,897 edges. Relationship lines require the endpoints and predicate words to occur in a retrieved passage. DEC-010 says this is not an ontology.

The scored 120-draft "PersonaRAG" row is base Llama plus train-only dense retrieval. It is not the Zerhoudi paper and it is not `persona_pipeline/jobs/persona_rag.py`. See `docs/evaluation/UNIFIED_120_COMPARISON.md`.

## Research database

`docs/research/manifest.csv` is the index. 126 artifacts, all on disk, none missing from the index, none on disk outside the index. 119 PDFs in `docs/research/papers`, plus derived reports, two rubrics, and two historical project files. Status counts from the 2026-10-03 index: 111 papers extracted and not claim-reviewed, 13 selective reviews, 2 rubrics reviewed. Extracted text is not stored. There is no embedding index and no query API.

Duplicates and errors:

- `[030]` and `[114] Edge 2025 - From Local to Global...` are byte-identical.
- Filename numbers 113, 114, 115, and 116 are each used twice. Numbers 019 and 020 are unused.
- `[006] Shao 2024 - Authorship Style Transfer ITDA.pdf` is a topological-superconductivity paper by Yingyi Huang.
- `[026] Przystalski 2026 - Stylometry...pdf` is a ventilator-pressure paper. The manifest titles already say so. The filenames do not.
- CharacterBot, APR, and CharLoRA occur in one file, `[005]`, whose authors are Zixiao Wang et al., not Li. ORPO and SimPO are not a local method paper. A substring search for "orpo" hits the word "corpora."

The 2026-10-03 index notes on QLoRA, StyleAdaptedLM, and RAGs to Style match the PDFs at abstract level. The RAGs to Style conclusion overstates Table 1. That is the main rhetoric-versus-table conflict found in the papers that were re-read.

## Paper findings that should change a decision

Citations are local PDF pages.

1. Dettmers et al., QLoRA, arXiv v1, 23 May 2023, pages 6 and 22. LoRA on all linear layers was required to match 16-bit Alpaca finetuning. Rank was not the driver once all layers were adapted. Pages 8–10: a small high-quality instruction set beat larger mixtures on Vicuna, and MMLU did not track chatbot quality. Page 8: they used cross-entropy even when preferences existed. Page 14: GPT-4 versus human Fleiss kappa 0.25. Page 15: they did not show 33B/65B parity with full finetuning. We already implement the efficiency result. Do not spend the next run on rank or 4-bit versus 16-bit.

2. Ramu et al., StyleAdaptedLM, pages 3 and 6. A LoRA trained on unstructured style text and merged into a separate instruction model preserved instruction following. Finetuning the instruction model itself on unstructured text hurt it. The paper states an 18.55 percent instruction drop for LLaMA. Page 8, Table 6: Llama 3.1 8B authorship-classifier accuracy rose from 0.36/0.39 with no finetuning to 0.92/1.00 with a style tag, and tinyMMLU stayed 63. Their direct baseline used an empty instruction, so it is not a measurement of our paired chat SFT. The schedule is the part that transfers.

3. Liu, Diddee, and Ippolito, StyleTunedLM, pages 1–2. Next-token LoRA on author text learns surface style and memorizes names. Masking names reduces copying and changes the continuation. Books were chunked to 256 tokens for their task. That chunk size is not evidence we should cut articles.

4. Wang et al., CharacterBot, filed under the Li filename, pages 4–8 and Table 1 on page 7. Qwen2.5-7B on 638 Lu Xun essays. Pretrain on essays plus GPT-4o-mini third-person paraphrases, then multiple-choice, generative QA, and sentence style transfer. CharLoRA is a shared factor plus a task-specific factor. Multiple-choice accuracy 0.880 versus 0.614 for Llama 3.1 8B and 0.734 for GPT-4o. Style-transfer BLEU 0.293 versus 0.127 for a Lu Xun style model. Page 8: removing APR drops a style score to 2.536 and style matching to 0.895. The appendix prompt produces "Lu Xun discusses..." That is the wrong transformation for a first-person writer. Do not adopt APR. The schedule, documents first and tasks second, is the idea worth testing. CharLoRA itself is a lower-priority implementation.

5. Liu, Agarwal, and May, ASTRAPOP, pages 1–9. Rewrite-into-a-style, with pseudo-parallel paraphrases and PPO, DPO, or CPO. DPO and CPO beat PPO on their joint score. Low-resource authors remain much weaker (page 9). LoRA rank 16 on query and value only (page 15). This is not open-ended generation. We have no Lemkin preference pairs. DEC-007 says the user cannot pick the more Lemkin-like draft.

6. Llama 3 herd report, page 2: post-training is SFT, rejection sampling, and DPO, chosen over PPO for stability. Page 16: SFT is cross-entropy on target tokens with the prompt masked. Page 24: short-only SFT caused a significant regression in long-context ability. Page 43's "quality matters more than quantity" sentence is about safety data, not a general SFT law. Do not cite it as one.

7. InstructGPT, page 1. The 1.3B model was preferred to 175B GPT-3 after demonstration SFT plus a reward model plus PPO. The relevant point is that the supervised target has to be the behavior you want. We already used that, narrowly, in the October label repair. We do not have the human rankings.

8. Liu et al., Lost in the Middle, pages 1–2. Long prompts use the beginning and the end more than the middle. This is an inference result. It supports keeping article endings in the supervised span. It does not say to finetune on retrieved passages.

9. Li et al., EMNLP 2024 Industry, pages 1 and 4. Long-context frontier models beat RAG on their QA sets. Not an 8B author-model result.

10. Neelakanteswara et al., RAGs to Style, page 4, Table 1. Flan-T5-small LaMP-7U ROUGE-1: 0.488 non-personalized, 0.504 BM25, 0.507 style embedding. LaMP-7T ROUGE-L ties at 0.447. The conclusion says the gain is significant. The table does not justify a style index as the next project.

11. Zhang et al., RAFT, pages 4–8. Finetuning with a gold document and distractors helps domain RAG. Training with only the gold document hurt the open QA sets they tried. Do this later, as its own hybrid arm, or it will confound the standalone model.

12. Hu and Collier, ACL 2024, pages 1–2. Persona variables explain under 10 percent of subjective-annotation variance. Prompting them helps modestly. Wang et al. on implicit style, page 1: few-shot imitation of ordinary authors is still weak, including blogs. Prompting is a required baseline, not the solution.

13. Cisar et al., PILOT, pages 1 and 6–7. Natural-language persona steering produces template-like synthetic text. Do not generate Lemkin instructions or APR paraphrases with another model for the next run.

14. Guo et al., LightRAG, page 7. They report win rates against NaiveRAG on agriculture, CS, legal, and mixed sets, for example 67.6 percent comprehensiveness on agriculture. Page 8: dropping original text sometimes did not hurt, because the graph summary had absorbed it. Our F-REL word-overlap check is a response to that risk. Their win rates are not our corpus.

## Our measurements

October relabel, EXP-20261003-005. Fresh adapter, 21,377 train rows, 2 epochs, 2,674 steps, max length 512, learning rate 1e-4, batch 1, accumulation 16. Best eval loss 1.3316. Supervised tokens: unknown. The only intended change from the previous adapter was the file: whole posts kept, sentence-complete fragments relabeled, mid-sentence cuts dropped (DEC-006). Early end-of-turn 0.650 to 0.550. Mid-sentence stops 0.633 to 0.342. Eligible completion 0.367 to 0.658. Not called a voice win at the time.

November checkpoint 250, segment-006 final report. 250 steps, 4,000 visits, 2,986,457 supervised tokens. Validation loss 2.7042 at step 250, and 2.7068 at step 200. Shares: articles 68.6 percent, continuations 20.2, openings 7.6, LinkedIn 2.6, X 1.1. 1,600 of 1,642 eligible blogs are used once as a full article. 274 blogs are also seen as an opening and a continuation.

EXP-20261112-001 `metrics/summary.json`, multitask minus relabel, retrieval off. Lower distance is closer.

- Style, n = 24, n_clusters = 24: mean −0.287, 95 percent interval −0.519 to −0.081, median −0.009.
- Blog-article style, n = 6: mean −0.087, interval −0.163 to −0.004.
- Fixed-length style, n = 12: mean +0.154, interval +0.017 to +0.305. Farther after the length control.
- Perspective, n = 24: mean −0.868, interval −1.233 to −0.521. Blog-article perspective interval includes zero.
- Task, n = 24: mean −0.206, interval −0.311 to −0.104. Worse.
- Blog-article words: interval about +849 to +972.
- Early EOS 0.25 versus 0.75. Writing quality was not scored. Calibration failed.

The six X rows are one prompt. The six LinkedIn rows are one prompt. The overall style mean is not a typical-cell result. The recorded decision to keep checkpoint 250 used the mean interval. An independent reviewer should not repeat that decision without the median and the repeated prompts.

Corpus audit, EXP-20261114-001. "So I had" is 0.14 percent of tokens and is not a stock social opening. EchoSign or Adobe Sign is 6.2 percent of tokens, 82 of those visits being complete articles. Base and relabel do not open the generic LinkedIn prompt with "So I had." Checkpoint 250 does.

Failed follow-ups, all fresh 250-step token-mean runs unless noted:

- Square-root loss, EXP-20261113-001. Opening perspective moved away, interval excludes zero. Validation loss was lower and was not the selector.
- Topic-free social instructions, EXP-20261113-002. Opening task moved away. The anecdote remained.
- Auxiliary ablation, EXP-20261114-002. All 1,600 articles kept. 89 short EchoSign visits replaced. Opening perspective +0.160, interval 0.022 to 0.304, farther. The anecdote remained. Adapter `d5bed69c…`.
- Instruction-pair wording, EXP-20261108-010, 1,130 steps. Writing interval includes zero.
- Inference length cap, EXP-20261112-002. No training. The clipped article stopped farther from the requested length.

Official 120-draft all-draft means, `docs/final_report_support/00_executive_summary.md`: no architecture leads every column. Relabel off has the most eligible drafts (77). Relabel plus dense RAG has the highest grounding pass rate among retrieval systems (0.883). Model F has style distance 0.739, and the topic-cluster interval against Relabel off includes zero. Model F persona utility is null. 52 of 120 Model F drafts contain a quantity the checker could not find, and 43 of those 52 passed judge grounding.

## Disagreements

- The November selection report says overall style is closer and the interval excludes zero. The same file's median is −0.009, and the LinkedIn contribution is one prompt counted six times. Both statements are in the artifact. The mean interval is not a robust author-style win.
- StyleAdaptedLM says "do not finetune the instruction model on raw style text." We finetune the instruction model on paired author text. The paper does not measure our pairing. Using their sentence as a direct condemnation of checkpoint 250 overclaims. Using their schedule as the untested alternative is fair.
- CharacterBot's APR ablation is a style-score result on Chinese essay questions. It is not evidence that third-person Lemkin paraphrases would help.
- The project name PersonaRAG and the LightRAG deployment are easy to describe as ontology-grounded. The code and DEC-010 say otherwise.
- Llama 3 page 43 is about safety-data quality. It should not be quoted as the reason to prefer a small Lemkin set over a larger one. QLoRA pages 8–10 can be quoted for dataset suitability, on a chatbot benchmark that is not ours.
- Validation loss favored the square-root adapter (2.6557 versus 2.7042). The persona rule rejected it because opening perspective moved away by 0.137. Article style moved closer and the articles became 372 words shorter. The square-root report's own next test is a narrower reweight, articles and continuations only. This audit ranks Alternative A above that test. A reviewer can reasonably prefer the narrower test if the goal is the smallest possible change.
- The first draft of this handoff recommended four 40-step blocks. That schedule is withdrawn. It asked for 640 LinkedIn visits from a pool of 458, dropped sentence-final continuations, and would have repeated articles. The replacement is Alternative A in the roadmap.

## Unresolved

- October supervised-token count. Without it, 2,674 steps cannot be converted into a token dose.
- Whether Lemkin is in the Llama 3.1 pretraining data. The comparison report already refuses that independence claim.
- Whether the 723 blog tails that end on a cleaned file ending, 144 of them with a "related" marker, are teaching conclusions or teaching footer text.
- Whether a long-document validation loss is still falling at step 250. The logged curve is not that measurement.
- Whether the existing October writing judge can pass its existing injection check on a future run. It did not on the November comparison. The rubric should not be edited to force a pass.
- Human admission of the five ontology blog candidates and of the 54 withheld multitask records.

## Recommendations to review

1. Do not run another joint token-mean variant. Sqrt weights, topic-free prompts, and auxiliary EchoSign deletion were the variants. They lost.
2. The four-block schedule in the first draft of this handoff is withdrawn. Forty LinkedIn steps need 640 rows, and the admitted pool has 458. If one run is approved, use Alternative A in `RECOMMENDED_ROADMAP.md`: the same 4,000 rows and 250-step cosine, 80 article steps, then a one-step rotation that keeps all 600 continuations and defers 320 articles into stage 2. No row is repeated. Format-pure steps also shift Adam update share, so the result is schedule plus step-share, not a pure reorder. Do not read a social score as topic-label evidence. Every X and LinkedIn instruction is still a generic placeholder. Alternative B, 307 steps and 150,722 extra tokens, is a confounded quality run for later. Win only if task adherence improves by an interval that excludes zero, style and perspective do not worsen by an interval that excludes zero, and article length does not collapse toward relabel. Report the repeated prompts as one cell each. Do not deploy stage 1 alone.
3. Do not start APR, CharLoRA, DPO, RAFT, or an EchoSign-article deletion as that run.
4. If the training run is not approved, freeze checkpoint 250 and spend the effort on the comparison that is actually missing: a prompt-only arm, checkpoint 250 on the 30-topic file with retrieval off, and one hybrid of that frozen adapter with the existing train-only index. Describe PersonaRAG-the-row as dense retrieval. State that ontology retrieval is not built. State the LightRAG coverage limit. Point the demo at whichever system the report will defend.

The evaluator stays `october-2026.v1`. Known defects to disclose, not to redesign: repeated short prompts in the 24-cell suite, writing unscored because calibration failed, gold-file family exposure, judge grounding that passes numbers the checker cannot find, and length confounding on surface style.
