# Fine-tuning review

Audit date: 2026-11-14. No training was started. Paper claims below were checked against the local PDFs. Our claims were checked against registered experiment reports and `experiments/EXP-20261112-001-multitask-persona-comparison/metrics/summary.json`. A finding is marked as a paper result, our result, or an untested extension.

The research index is `docs/research/manifest.csv` plus `docs/research/INDEX.md`. It is a 2026-10-03 inventory of 126 files, not a retrieval database. There is no paper schema beyond that CSV, no stored extracted text, and no search API. One hundred eleven papers are marked extracted and not synthesized. Eight had selective abstract-level notes. This review does not treat those notes as results.

CharacterBot, Authorial Perspective Reframing (APR), and CharLoRA appear in one local paper: Wang et al., filed as `[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf`. The filename author is wrong. The PDF authors are Zixiao Wang, Duzhen Zhang, Ishita Agrawal, Shen Gao, Le Song, and Xiuying Chen. ORPO and SimPO are not the subject of any local paper. "ORPO" as a substring of "corpora" makes a naive full-text search useless. Direct preference optimization appears in the Llama 3 report, in ASTRAPOP, and in surveys. It is not an implemented trainer here.

## What we actually train

The retained research adapter is token-mean checkpoint 250.

- Experiment: `experiments/EXP-20261111-010-multitask-training/continuations/segment-006`.
- Fresh rank-16 QLoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. Not a continuation of the October adapter.
- 250 optimizer steps, one pass, 4,000 visits, 2,986,457 supervised tokens.
- Validation loss, 16 short or medium rows: 2.8804 at step 50, 2.7777 at 100, 2.7225 at 150, 2.7068 at 200, 2.7042 at 250.
- Adapter sha256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
- Token shares of that run: articles 68.6 percent, continuations 20.2 percent, openings 7.6 percent, LinkedIn 2.6 percent, X 1.1 percent.

The October relabel adapter is a different model, `lemkin_lora_relabel`, EXP-20261003-005. It trained the same rank, learning rate 1e-4, batch 1, and accumulation 16 for 2 epochs and 2,674 steps on 21,377 rows at max length 512. Supervised-token count for that run was not recorded. Row exposures are 42,754. Those 2,674 steps are not 10 times the learning of the November run. November supervised about 2.99 million tokens in 250 steps. October's token count is unknown because the sequences were capped at 512 and the telemetry did not keep the label count.

## What the papers say, and what they do not say

### QLoRA is the right efficiency method, not a style result

Dettmers et al., local arXiv v1, 23 May 2023, PDF pages 1–2 and 6. QLoRA backpropagates through a frozen 4-bit model into LoRA. NF4, double quantization, and paged optimizers are the memory mechanisms. On LLaMA 7B Alpaca, LoRA on all linear layers was required to match a tuned 16-bit baseline. Query and value adapters alone did not. With adapters on all layers, rank was not the driver of Alpaca Rouge-L (PDF page 22, Figure 4).

Our package config matches that practical finding: NF4 4-bit Llama 3.1 8B Instruct, rank 16, alpha 32, and all seven projections. That is an implementation of their efficiency result. It is not evidence that rank 16 is optimal for author style, and the paper never measured author style.

The same paper's data result matters more than its quantization result. A small high-quality set (OASST1) produced a chatbot close to ChatGPT on Vicuna, while much larger instruction mixtures did not transfer (PDF pages 8–10). MMLU and chatbot quality diverged. They trained with cross-entropy even when a dataset contained preferences (PDF page 8). GPT-4 judgments had weak sample-level agreement with humans, Fleiss kappa 0.25, and preferred GPT-4's own outputs (PDF page 14). Their limitation section says they did not show that 4-bit QLoRA matches full 16-bit finetuning at 33B and 65B (PDF page 15).

Paper result: 4-bit LoRA on all layers can match 16-bit finetuning on the benchmarks they ran, and dataset suitability dominates dataset size for chatbot behavior. Our result: we already use that architecture. Untested extension: changing rank, targets, or switching to full finetuning. Recommendation: do not spend the next run on rank or quantization.

### Direct instruction-model SFT on raw author text is the weaker baseline

Ramu et al., StyleAdaptedLM, local PDF pages 1–3 and 6–8. They train a LoRA on a base model with unstructured style text, then add that delta to a separate instruction-model's weights. The direct baseline finetunes the instruction model on the same unstructured text, with an empty instruction field and the corpus as the output. The paper says that direct baseline weakens instruction following, and it states an 18.55 percent drop for LLaMA (PDF page 6). The merge preserves instruction-following accuracy and raises an authorship classifier's accuracy. On Llama 3.1 8B, their Table 6 (PDF page 8) lists CNN/BBC classifier accuracy of 0.36/0.39 with no finetuning, 0.88/0.99 without a style tag, and 0.92/1.00 with a style tag. TinyMMLU stays 63 (appendix table).

This is not a measurement of our paired chat SFT. Our rows have a user instruction and an assistant target, and the loss is on the assistant tokens. The paper still draws the distinction we have not tested: style statistics can be learned from unlabeled documents, and mixing that objective into the instruction model is how they damaged instruction following. Their style tags are a single source label such as `[[BBC]]`, not a topic.

Liu, Diddee, and Ippolito, StyleTunedLM, local PDF pages 1–2 and 5. They next-token-finetune Llama-2 7B on author books cut into 256-token chunks. Generations move toward the author's lexical, syntactic, and surface features and memorize names. Masking person names in the loss reduces that copying and also changes the story, because the next tokens depend on the name. They merge the style LoRA with a LoRA trained on LIMA so the model can follow instructions again. They ask for a later test on authors who are not in the pretraining corpus. Our comparison report already refuses to claim that Llama 3.1's pretraining is independent of Lemkin.

Paper result: surface style is learnable from author text, content memorization comes with it, and instruction following is a separate adaptation. Our result: checkpoint 250 learned long Lemkin-like articles and also emits a specific autobiographical opening on an underspecified social prompt. Untested extension: a style LoRA trained on complete documents and then a separate format SFT, which is the leading recommendation. Their 256-token chunks are not evidence that we should cut articles. Their task was continuation, not a finished article with its original ending.

### CharacterBot is one author, one language, and a different task

Wang et al., PDF pages 1–9. CharacterBot is Qwen2.5-7B-Instruct trained on 638 Lu Xun essays. Pretraining is next-token prediction on the essays and on GPT-4o-mini third-person paraphrases (APR). Finetuning is multiple-choice questions, generative questions, and sentence style transfer, about 1,900 instances each (Table 2, PDF page 7). CharLoRA keeps one shared low-rank factor from pretraining and a separate factor per task. Rank is 64. Pretraining context is 2,048 for three epochs. Finetuning context is 1,024 for three epochs (PDF pages 6–7).

Table 1, PDF page 7: multiple-choice accuracy 0.880 versus 0.614 for Llama 3.1 8B, 0.787 for Qwen2.5-7B, and 0.734 for GPT-4o. Style-transfer BLEU 0.293, ROUGE-1 0.410, and style matching 0.937, against LuXun-GPT at 0.127, 0.283, and 0.387. The prose on PDF page 8 says removing APR drops the generative style score to 2.536 and style matching to 0.895. The extracted figure text lists multiple-choice accuracy of 0.880 for both the full model and the no-APR ablation, so the reported APR gain is on style scores, not on that accuracy. Vanilla LoRA is worse than CharLoRA on their bars. The absolute gaps on the automatic style-transfer metrics are small next to the gap versus an untuned model.

The APR prompt in the appendix asks for a modern-Chinese third-person paraphrase that inserts the author's name. The worked example turns Lu Xun's sentence into "Lu Xun discusses..." That is a summary about the author. It can teach the model to talk about him. It is not a demonstration that third-person reframing preserves a first-person English blogger. The questions and the style-transfer pairs are GPT-4o generations validated by humans. Style-transfer BLEU against the author's own sentences rewards overlap with the source essay. The limitations section says the model reproduces statistical patterns, not a cognitive faculty, and that novels remain open (PDF pages 9–10).

Paper result: on this Chinese essay benchmark, pretraining plus three synthetic tasks beats prompting and a style-transfer baseline, and their ablations attribute part of the style score to APR and part of the task performance to the shared-plus-task LoRA. Our result: we have not trained APR text, CharLoRA, multiple-choice opinion items, or a style-transfer rewrite task. Recommendation: do not make APR or CharLoRA the next run. The transferable idea is the schedule, pretrain on the author's own documents and then finetune format-specific tasks. The mechanism is not.

### Preference optimization needs preferences we do not have

Liu, Agarwal, and May, ASTRAPOP, local PDF pages 1–9 and 15–18. The task is to rewrite a source text into a target author's style while keeping the meaning. They build pseudo-parallel pairs by paraphrasing the target author's text, supervised-finetune a reference model, and then apply PPO, DPO, or contrastive preference optimization against an authorship reward. DPO and CPO beat PPO on their joint score. The limitations section says low-resource individual authors remain much weaker than the higher-resource setting (PDF page 9). LoRA is rank 16, alpha 32, dropout 0.05, on `q_proj` and `v_proj` only (PDF page 15). Training times in their Table 17 are hours to tens of hours on A40 GPUs, and the reward-model pipeline is extra.

Llama 3, PDF page 2, chooses SFT, rejection sampling, and DPO over PPO because the RL algorithms were less stable. PDF page 16: SFT is cross-entropy on target tokens with prompt tokens masked, then DPO on recent human preference batches. That is the post-training recipe of the base model we start from. It is not a recipe for an author for whom we have no preference pairs.

InstructGPT, PDF page 1: the 1.3B InstructGPT model was preferred to 175B GPT-3. The method is human demonstrations, then a reward model, then PPO. DEC-007 records that this user cannot choose which draft sounds more like Lemkin, so human voice preference is not a selector. An automatic authorship reward would be a new evaluator, and the October policy already excludes the old TF-IDF authorship score from selection.

Paper result: when a rewrite reward exists, DPO can beat SFT and PPO on that reward. Our result: no Lemkin preference pairs exist. Recommendation: do not start DPO, ORPO, or SimPO on this adapter. ORPO and SimPO are not in the local corpus as methods we could implement from a primary paper.

### Long context and long documents

Llama 3, PDF page 24. Using only short SFT data caused a significant regression in the long-context ability the model had learned in pretraining. They put long documents back into SFT as synthetic question answering, summarization, and code reasoning, with the full document in context. The lesson for us is the mixture, not the synthetic questions. A short-only stage would risk the article behavior checkpoint 250 has learned. A long-dominated token mean is the mirror image, and it is what we measured.

Liu et al., Lost in the Middle, local PDF pages 1–2. On multi-document question answering and key-value retrieval, accuracy is higher when the relevant item is at the beginning or the end than when it is in the middle. This is an inference-context result. It is not a finetuning result. It does say that a conclusion placed at the end of a training document sits in a position these models already use. Cutting the tail to fit 512 tokens, which the October data did, removes that position. The November plan keeps the cleaned tail. The corpus audit found that 723 of 1,642 train blogs end on the cleaned file tail rather than sentence punctuation, and 144 have a "related" marker in the last 400 characters. Those tails are file endings. They are not all rhetorical conclusions.

Li et al., EMNLP 2024 Industry, PDF pages 1 and 4. On their long-document QA sets, long-context Gemini and GPT-4 beat a Contriever RAG pipeline, and a self-routing hybrid matched long context at lower cost. Those are not 8B QLoRA models, and the task is answering from a supplied context. It does not say a standalone author model should absorb its knowledge by reading retrieved chunks during training.

Wu and Deng, ZeroStylus, local PDF pages 1 and 6–7. Zero-shot sentence-level style transfer plus paragraph-level structure beats their zero-shot baselines on long text. It is an inference procedure. It does not train an author model, and the limitations say the comparison is against strict zero-shot systems.

### Retrieval personalization is a small effect in the one style-retrieval paper

Neelakanteswara, Chaudhari, and Zamani, RAGs to Style, PERSONALIZE 2024, PDF page 4, Table 1. Flan-T5-small, LaMP-7U, k = 1: ROUGE-1 is 0.488 with no personalization, 0.504 with BM25, and 0.507 with a style embedding. ROUGE-L on LaMP-7T is 0.447 for both BM25 and the style embedding. Table 3: k = 3 is worse than k = 1. The conclusion calls this a significant gain. The table is a few thousandths of ROUGE over BM25, and one cell is a tie. The 2026-10-03 index said the same thing and was right. This paper does not justify a style-retrieval index as the next investment, and it does not study Llama or long blogs.

RAFT, Zhang et al., local preprint, PDF pages 4–6 and 8. Finetuning with the gold document plus distractors beats domain finetuning alone and beats RAG on an untuned model, on PubMed, Hotpot, and API-documentation sets. The useful fraction of training rows that contain the gold document varies by dataset from 40 to 100 percent. Training on only the gold document, with no distractors, did poorly on the open QA sets they tried. This is a hybrid-system method. Using it now would train the standalone model to expect a context block. It belongs after the standalone candidate is frozen, as its own arm.

### Synthetic persona text has a known failure mode

Cisar et al., PILOT, local PDF pages 1 and 6–7. Structured psycholinguistic controls change synthetic persona text, and natural-language persona prompts produce template-like organization and explicit self-identification. The limitations say the personas are synthetic. Combined with CharacterBot's GPT-4o questions, this is negative evidence for inventing Lemkin instructions, topic labels, or third-person reframes with another model.

Hu and Collier, ACL 2024, PDF pages 1–2. Persona variables explain less than 10 percent of the variance in existing subjective annotation sets. Prompting those variables gives a modest, statistically significant lift. That is demographic role prompting, not author finetuning. It is negative evidence that a persona paragraph will carry the project. Wang et al., the implicit-style paper, PDF pages 1 and 4, find that in-context imitation of ordinary authors remains weak on email, blogs, news, and forums. Prompting is a baseline, not the method.

### The index's two wrong PDFs

`[006] Shao 2024 - Authorship Style Transfer ITDA.pdf` is Yingyi Huang, "Topological superconductivity in superconducting chiral topological semimetals," dated 12 August 2025. `[026] Przystalski 2026 - Stylometry Human vs LLM Texts.pdf` is Diao, Wang, Wei, and Li on ventilator pressure. The manifest titles already record the real papers. The filenames do not. Neither file supports an authorship or stylometry claim.

`[114] Edge 2025 - From Local to Global A GraphRAG Approach to.pdf` has the same SHA-256 as `[030] Edge 2024 - GraphRAG.pdf`. It is one paper stored twice.

## Our experiments, reconciled with those papers

### October: the gain was the label, not a new objective

DEC-006 and EXP-20261003-004. The previous file supervised `<|eot_id|>` on slices whose prompt said the whole post was finished, including mid-sentence cuts. The relabel run kept whole posts, relabeled sentence-complete fragments as openings or continuations, and dropped mid-sentence cuts and transcript fragments. Rank, learning rate, epochs, batch, and sequence length stayed fixed. Early end-of-turn on the 120-answer comparison fell from 0.650 to 0.550, and mid-sentence stops fell from 0.633 to 0.342 (EXP-20261004-003). Eligible completion in the unified rescore was 0.3667 versus 0.6583 (EXP-20261004-007). The notes did not call this a voice win. On the later 24-prompt suite, relabel's raw style distance versus base has a 95 percent interval that includes zero (mean difference −0.176, interval −0.498 to 0.166). Its fixed-length style distance versus base does not (mean −0.765, interval −0.993 to −0.558, n = 12). Relabel also stops early (early EOS 0.75) and, on the repeated X prompt, echoes the length instruction.

This matches the instruction-tuning papers on one point only: the supervised span has to be the span the prompt requested. It does not match a claim that two epochs or 512 tokens are the right author-model recipe.

### November: full articles changed length and stopping

Checkpoint 250 versus relabel, retrieval off, from `metrics/summary.json` in EXP-20261112-001. Lower style and perspective distance is closer to the author profile.

| Contrast, multitask minus relabel | n | Mean | 95 percent interval | Median |
|---|---:|---:|---|---:|
| Style distance, overall | 24 | −0.287 | −0.519 to −0.081 | −0.009 |
| Style distance, blog articles | 6 | −0.087 | −0.163 to −0.004 | −0.087 |
| Fixed-length style, overall | 12 | +0.154 | +0.017 to +0.305 | +0.211 |
| Perspective, overall | 24 | −0.868 | −1.233 to −0.521 | −0.799 |
| Perspective, blog articles | 6 | interval includes zero | −0.199 to +0.111 | −0.154 |
| Task adherence, overall | 24 | −0.206 | −0.311 to −0.104 | −0.090 |
| Words, blog articles | 6 | about +910 | +849 to +972 | +956 |

Completion is 0.833 versus 1.0. Early EOS is 0.25 versus 0.75. Length-cap rate is 0.125 versus 0. Writing quality was not scored.

The overall style interval excludes zero, which is the recorded reason to keep checkpoint 250. The median style gap is −0.009. The LinkedIn stratum is six copies of one prompt, and its style difference is −1.208 with a zero-width interval. That single prompt is counted six times in an overall contrast whose file records `n_clusters: 24`. The October policy says repeated sources should be clustered. This suite did not collapse them. The durable, distinct-document results are the article-length increase and the lower early-EOS rate. Fixed-length style moves the other way. Task adherence is worse. Article perspective is not separated from zero.

The corpus audit explains the social failure without blaming a repeated social template. "So I had" is 4,157 tokens, 0.14 percent of supervised tokens, in four source documents. It is not a stock LinkedIn opening. EchoSign or Adobe Sign is 186,334 tokens, 6.2 percent, in 90 documents and 171 visits, of which 82 are complete articles. Base and relabel do not open the generic LinkedIn prompt that way. Checkpoint 250 does, on all six copies, and on 4 of 6 distinct LinkedIn topics. The audit's own words: learned amplification under an underspecified prompt.

That is the StyleTunedLM memorization result, in our data. The anecdotes are authentic. Token-mean training put 68.6 percent of the loss on complete articles, so the article voice is what the model learned to deploy when the social instruction did not pin the topic.

### What we already tried, and what failed

| Run | Change | Result against checkpoint 250 | Paper this resembles |
|---|---|---|---|
| EXP-20261108-010 | Independent versus original blog instructions, 1,130 steps, max 512 | Paired writing difference −0.009, interval includes zero | Instruction wording is not the missing method |
| EXP-20261110-010 | 384 full documents, 24 steps, 307,609 tokens | Style/coherence interval includes zero. "So I had" in 5 of 8 outputs | Too small to be the article model |
| EXP-20261113-001 | Square-root length weights. Article loss share 68.6 to 57.7 percent. X share 1.1 to 4.8 percent | Opening perspective +0.137, interval 0.009 to 0.297, farther. Article style moved closer and articles became 372 words shorter | A scalar reweight is not CharLoRA and is not a second stage |
| EXP-20261113-002 | Topic removed from 700 X and 300 LinkedIn instructions only | Opening task moved away. The EchoSign opening remained | Topic-free social is worse, which argues against dropping topics |
| EXP-20261114-002 | 89 auxiliary EchoSign visits replaced. All 1,600 articles kept | Opening perspective +0.160, interval 0.022 to 0.304, farther. "So I had" remained | The short copies are not required for the anecdote |
| EXP-20261112-002 | Length sentence and a larger article cap | The clipped article stopped, farther from the requested length | Inference wording is not the training fix |

Validation loss on the square-root run was lower (2.656 at step 250 versus 2.704). The persona comparison still rejected it. Loss on 16 short rows is not the selection metric. The token-mean curve is flat from step 200 to 250 (2.7068 to 2.7042). More steps of the same mixture are not promised by that curve, and the curve cannot see article endings.

### Are we undertraining, oversampling, or supervising the wrong behavior?

All three are partly true, and they are not the same knob.

We are not leaving the blog corpus on the table. 1,600 of 1,642 eligible train blogs are complete-article visits. Forty-two blogs were unused because the plan capped articles at 1,600. Two exact duplicate pairs and five shared openings were found. Duplication is not the main defect. 274 blogs appear three times: article, opening, and continuation. The opening's end-of-turn is an interior boundary. That is legal for an opening task. It also teaches a blog's first anecdote as a complete answer.

We are under-weighting short posts, not under-sampling their visit count. Seven hundred X visits and 300 LinkedIn visits are only 3.7 percent of supervised tokens. The X pool has 8,741 eligible posts, so most authentic short posts are unseen. Square-root weighting raised their share and hurt perspective. The failure means "change the scalar inside a mixed window" is a tested negative. It does not mean short posts should stay at 1.1 percent.

We are supervising the behavior the loss can see. Token-mean on this plan is article continuation. The model writes long articles, stops early less often, and answers a vague social prompt with an article opening. October fixed the opposite bug, stopping too early, by aligning the end-of-turn with the requested span. November kept that idea for openings and then buried it under article tokens.

250 steps are not equivalent to the October dose, and they are also not obviously too few for this objective. The loss plateau and the failed reweight say the objective and the mixture are the constraint. A longer run of the same 4,000 visits would mostly re-expose the same 82 EchoSign articles and the same 274 triple-counted blogs.

## Methods we have not tested, in the order the evidence supports

1. Two-stage training on the same instruct checkpoint. Stage 1 is the 1,600 complete articles, including their real endings. Stage 2 is format-balanced SFT, with its own optimizer steps per format, topics left in the instruction, and no synthetic text. This is the part of StyleAdaptedLM and CharacterBot that matches our data. It is not their merge math, their third-person paraphrases, or their extra LoRA factors.

2. A later, confounded expansion: the 42 unused articles, all 458 LinkedIn rows, and 712 additional X posts. One row once. This adds about 5 percent more supervised tokens and 23 percent more steps. It is not the schedule test, and the social instructions remain the generic placeholders.

3. A long-document validation slice taken from the frozen validation blogs, so a later decision about more steps is not made on 16 short rows. This is a training control. It is not a new rubric.

Not recommended as the next run:

- APR. High risk of teaching third-person summary. The paper's own example does that.
- CharLoRA. Real on their benchmark, modest next to the gain over an untuned model, and a new implementation. Our failed sqrt run is not a test of it, so it stays open and lower priority.
- DPO, ORPO, SimPO, and RLHF. No voice preferences, by decision. ASTRAPOP's reward would be a new judge.
- More epochs of the current 4,000-visit token-mean plan. Loss is flat, and three variations at 250 steps did not beat it.
- Deleting the 82 EchoSign articles. They are authentic. The auxiliary ablation already showed the short copies are not required. Holding the articles out would be a causal control, and it would discard the documents the project wants to preserve. It is not the quality strategy.
- RAFT, style-embedding retrieval, and ontology retrieval. They change the system under test. They do not tell us how to train the standalone model.
