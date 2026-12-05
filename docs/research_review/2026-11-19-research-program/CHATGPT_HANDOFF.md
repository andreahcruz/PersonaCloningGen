# Research-program handoff — 2026-11-19

Checkpoint 250 is the current baseline (`11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`). It is not declared optimal. No training was started. The unused blog test file was not generated. Detail is in this directory.

## 1. Most important technique we have not used

**Separate style from supplied content, and score that split.** The local papers that bear on it are Liu, Diddee, and Ippolito (name masking and memorized content, `[039]`), StyleVector (training-free style direction, `[064]`, arXiv:2503.05213v1), and RAGs to Style (style exemplars, not topic retrieval, `[062]`). Our loss still asks the model to reconstruct an article from a title, and our selector is one surface z-score (`voice_distance.py`). Jangra et al. (`[063]`, arXiv:2508.06374v2, 14 Oct 2025) is the evaluation half of the same gap: one metric is not a style decision. The local PDF does not call that paper EMNLP 2026.

Panza, GLASS, and the style-eliciting-prompt paper are not in the 119-PDF library. They are not cited as results.

## 2. Strongest conclusion the experiments support

Full-document, assistant-only, token-mean QLoRA on Llama 3.1 8B Instruct is a reproducible long-form blog prior. Blog tasks are 96.4% of the loss. Seed 43 matched the loss curve to within 0.010 per step (`EXP-20261118-003`). Against the older 512-token relabel adapter, mean style moved closer and articles got long (`EXP-20261112-001`, `EXP-20261114-001`). On the 30-topic panel, retrieval-off checkpoint 250 is closer in style than the base, the structured persona prompt, and the relabel adapter (`EXP-20261114-004`: 0.568 versus 1.043, 0.892, and 0.750).

## 3. Most misleading past conclusion

Reading "keep checkpoint 250" as "the recipe won a fair search." The social expansion, the raw-text transfer, and the extra blog epochs are real results and confounded ones. Style intervals that include zero are failures to clear a 0.05 bar, not proofs of equivalence: the one-epoch interval was [−0.080, 0.073] (`EXP-20261118-001`). "DPO failed" is false; the negatives were invalid (`EXP-20261117-003`). The 2026-11-14 evidence matrix says StyleAdaptedLM was not implemented; `EXP-20261116-001` later implemented that transfer and lost on October style while the writing judge moved the other way.

## 4. Could a weaker adapter win once retrieval is added?

**Not on the arms we have measured.** Dense retrieval made the base closer (style 1.043 to 0.906) and checkpoint 250 farther (+0.126, interval above zero) and did not put the base or the relabel adapter ahead of checkpoint 250 off. Claim support for checkpoint 250 plus the train-only index was 0.996 on 101 cells. So retrieval changes the tradeoff and does not, in this panel, reverse the winner.

**Still open** for seed 43, blog-only step 215, and the raw-text adapter. Those have no retrieval cross. LightRAG F-REL was measured on the October relabel adapter and a partial graph (2,713 of 13,140 documents), not on checkpoint 250. `persona_rag.py` is not the scored system. Style-exemplar retrieval is not implemented.

## 5. Best next experiment before more fine-tuning

Rescore saved drafts for unsupported links and stock openings (no GPU), then a 12-prompt pilot: base, checkpoint 250, seed 43, and blog-only step 215, each retrieval-off and with the same filtered `lemkin_train_only` hits. Identical prompts. No all-blog adapter, because that run trained on its validation and test text. No unused test file. A reversal is a sign change of the style gap. If the gap does not change sign at the scale of the already observed 0.13 style shift, stop adding retrieval machinery.

## 6. Most promising new fine-tune

A 60-step continuation from checkpoint 250 at 1e-5, two arms, 1,829 train-only blogs. Arm A repeats the title. Arm B masks person-name tokens in the loss. One training seed unless the development gate passes. This is the Liu et al. memorization control, aimed at the EchoSign opening that survived auxiliary deletion (`EXP-20261114-002`). Extractive briefs stay a separate later cell if the failure is invented numbers rather than names. Do not combine them.

## 7. Shortest defensible path

1. Scorer on saved outputs.
2. Four-adapter by two-pipeline pilot.
3. Style-exemplar add-on only if factual context hurts every finetuned model.
4. Name-mask continuation versus a matched title-only continuation.
5. EchoSign article holdout only if masking fails.
6. One look at the unused 16+16 blog test, only for a survivor.

That path can change which system is deployed, including a reversal that leaves checkpoint 250 as the retrieval-off writer and not the factual-mode writer. It does not claim an optimal model over methods that were never run. Rank search, another epoch, rewrite-DPO, and a social adapter before audited topics are outside the path.

## Library coverage

119 primary PDFs, 111 still `TEXT_EXTRACTED_NOT_SYNTHESIZED`, 8 selective in the manifest (`docs/research/INDEX.md` and a fresh count of `manifest.csv`). This program opened the priority PDFs named above. It did not read all 119.
