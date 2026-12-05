# Literature method matrix

Date: 2026-11-20. Claims below are taken from the local PDF text, not from the filename. A method is **exactly implemented** only when this repository ran that method's training or inference procedure. A nearby run is **related**. A run that did not satisfy its own validity rule is **attempted but invalid**. Otherwise the method is **not implemented**.

Panza, PerFine, GLASS, and EDITORS are not in `docs/research/papers/`. A first-two-page scan of all 119 PDFs found those strings only as ordinary words ("glass") or as Kojima's "eliciting" in a different paper. Their methods are not described here and were not implemented.

## Style methods

| Method | Local file and version | What the PDF actually does | In this repository | Gap |
| --- | --- | --- | --- | --- |
| CharacterBot | `[005]`, authors Wang, Zhang, Agrawal, Gao, Song, Chen. arXiv:2502.12988v3, 24 Jul 2025. Filename says Li. | Pretrain on original essays plus authorial-perspective reframes, then fine-tune multiple-choice questions, generative questions, and style transfer. CharLoRA keeps one shared style matrix and task-specific matrices. Training questions were produced by GPT-4o and checked by people. Case study is Lu Xun. | **Not implemented.** | Multitask token-mean QLoRA reconstructs an article from a title. It does not reframe perspective, answer opinion questions, transfer style from a source sentence, or use CharLoRA. |
| Panza | Absent. | Not read. | **Not implemented.** | No local method to reproduce. The reverse-instruction design in this experiment follows the requested comparison, not an unread paper. |
| TinyStyler | `[082]`, Horvitz et al. arXiv:2406.15586v2, 7 Nov 2024. | An 800M model is trained to reconstruct text from a paraphrase while conditioning on a pre-trained authorship embedding. At inference it rewrites a source text toward a few target-style examples. A later filter-and-finetune step is described. The task is meaning-preserving rewrite, not topic-to-essay. | **Not implemented.** | `EXP-20261117-003` tried to build meaning-preserving negatives and did not produce valid preference pairs. That is a different method and it did not reach training. |
| StyleVector | `[064]`, Zhang et al. arXiv:2503.05213v1, 7 Mar 2025. | Training-free. Generate a style-agnostic answer, subtract its hidden activations from the author's answer, and add that direction back at decode. The abstract reports an 8% relative personalized-generation gain and about 1700× less storage than PEFT on their benchmarks. | **Not implemented.** | No activation-steering path is used for checkpoint 250. |
| StyleAdaptedLM | `[067]`, Ramu et al. arXiv:2507.18294v1, 24 Jul 2025. | Train a LoRA on a base model over unstructured style text, then add that delta to a separate instruction-following model. The figure's source tag was part of their setup. | **Related experiment performed.** | `EXP-20261116-001` trained a blog LoRA on non-instruct Llama 3.1 8B and applied it to the instruct model. The run omitted the paper's source tag. Data, step count, template, and initialization also differed from checkpoint 250, so the style loss is not an isolated test of the merge. October style moved away. |
| RAGs to Style | `[062]`, Neelakanteswara, Chaudhari, Zamani. PERSONALIZE 2024, pages 119–123. | Wegmann style embeddings, averaged per user. Retrieve k profile documents by cosine to that average, then fine-tune Flan-T5. Table 1, Flan-T5-small, k=1, LaMP-7U: ROUGE-1 0.507 for style retrieval versus 0.504 BM25 and 0.488 non-personalized. | **Not implemented.** The selector attempted in this run is **attempted but invalid.** | `EXP-20261119-001` appended two frozen excerpts that were identical for every topic. That is not style-embedding retrieval, and it did not improve October style. This run's centroid selector returned one train essay for every development title and did not beat a random off-topic essay on held-out style cosine. Condition E was not generated. |
| PerFine | Absent. | Not read. | **Not implemented.** | No local method. |
| GLASS | Absent as a method paper. | Not read. | **Not implemented.** | No local method. |
| EDITORS | Absent. | Not read. | **Not implemented.** | No local method. |

## The two style-evaluation papers

These are the two local papers whose main result is how to evaluate style, rather than a generator.

| Paper | Version | What it evaluated | In this repository | Gap |
| --- | --- | --- | --- | --- |
| Jangra, Sarrafzadeh, Cucerzan, de Wynter, Jauhar. `[063]` | arXiv:2508.06374v2, 14 Oct 2025. The local PDF does not say EMNLP 2026. | Whether BLEU, embeddings, style embeddings, and LLM judges discriminate style. The abstract's claim is that ensembles beat any single evaluator. Settings include domain discrimination, authorship attribution, and personalized versus non-personalized text. | **Not implemented** as their benchmark. | October selection is still one surface z-score. This experiment reports separate components and does not publish a new combined score. It does not run their eight-task benchmark. |
| Wang, Tripto, Park, Li, Zhou. `[004]` | arXiv:2509.14543v1, 18 Sep 2025. Title: Catch Me If You Can? | Few-shot imitation of everyday authors, scored by an ensemble of authorship attribution, authorship verification, style matching, and AI detection. The abstract says structured news and email are easier than blogs and forums. | **Not implemented** as their protocol. | A character 4-gram distance was calibrated here as a local verifier. It is not their ensemble, and it was not used as a promotion rule. |

Two other local files are easy to mistake for those papers. Rezaei `[065]` is a NAACL 2025 student-workshop proposal. Its related-work section says evaluation is future work, so it is not a completed evaluation method. Logacheva et al. `[087]`, HumEval 2022, studies detoxification. They report weak correlation between automatic metrics and manual judgments, and they name ChrF and BERTScore as partial proxies on that task. Neither protocol was implemented.

## What remains genuinely unexplored

Unexplored, with a local PDF: CharacterBot's perspective reframing, opinion questions, style-transfer task, and CharLoRA; TinyStyler's authorship-embedding rewrite; StyleVector's activation direction; RAGs to Style's Wegmann retrieval plus generator fine-tune; Jangra's and Wang's evaluation protocols.

Unexplored and unread, because the PDF is not local: Panza, PerFine, GLASS, EDITORS, and the style-eliciting-prompt paper named in the 2026-11-19 review.

Explored only as a confounded or invalid neighbor: StyleAdaptedLM's base-to-instruct delta; fixed style excerpts; a centroid exemplar selector that collapsed to one essay.
