# Reverse-instruction handoff

Experiment: `experiments/EXP-20261120-002-reverse-instruction-sft`. Conclusion: **no demonstrated improvement.** Checkpoint 250 stays. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No adapter was promoted. The untouched blog test was not used. Guided generation was not run.

## Answers

1. All 1,829 eligible train articles produced a reverse instruction. None were dropped. Retention is 100%.
2. The builder did not misstate a body argument, because it did not write one. Each central argument restates the title inside a closed task frame. The contrast line is a flag, not a named tradeoff, and it appears on 1,742 articles. Four title strings occur twice; each pair was already in the admitted train set, with the same family and a different body. The audit is automated and locally inspected, not human-approved.
3. Yes. Both arms supervised 2,242,959 target tokens on the same articles, in the same order. Arm B used 242,169 prompt tokens and Arm A used 124,542.
4. Yes. Both reached step 115 from checkpoint 250. Arm A finished in one process. Arm B stopped at steps 59 and 87 because host RAM fell under 1 GiB, then resumed and finished. The resumed Hugging Face loss is not the 115-step loss.
5. No. On the 24 title-only development topics, Arm B’s October style difference versus checkpoint 250 is −0.013 [−0.103, +0.071].
6. Guided generation was not run. A non-leaking brief could not be built for a held-out article.
7. Style did not improve. Perspective got worse for Arm B: +0.141 [+0.032, +0.256].
8. No. Arm B’s drafts are shorter (560 words versus 714). The first-200-word style difference is +0.038 [−0.025, +0.102], which is not an improvement. Arm A’s first-200-word style is worse, and that interval excludes zero.
9. Pooled topic coverage for Arm B includes zero (−0.018 [−0.081, +0.037]). Dear SaaStr topic coverage falls (−0.086 [−0.173, −0.012]). The writing-quality judge was not run, so coherence is unavailable. Sentence-final rate and repetition do not show a clear change.
10. No. Arm B minus Arm A on October style is −0.030 [−0.097, +0.039]. The richer instruction is not better than the matched title-only continuation, and neither beats checkpoint 250.
11. No candidate cleared the development gate. Confirmation was not generated.
12. Yes. Checkpoint 250 remains the reference.
13. The strongest challenge is Arm B’s perspective distance. The extra instruction moved authorial perspective away from the October profile, with an interval that excludes zero, and it did not buy an October style gain.
14. The next literature-backed fine-tuning method that is still unimplemented is CharacterBot’s authorial-perspective supervision. It is not ready: this repository has no human-audited, non-leaking opinion labels, and CharLoRA is a different layout. TinyStyler is the other unimplemented fine-tune, and it is a meaning-preserving rewrite rather than title-to-article training. Another title-only epoch is not supported by Arm A.

## Files

The scored contrasts are `metrics/development_contrasts.json`. The 72 drafts are `PAIRED_GENERATIONS.jsonl`.
