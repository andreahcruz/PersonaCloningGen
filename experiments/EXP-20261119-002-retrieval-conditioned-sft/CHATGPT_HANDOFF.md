# ChatGPT handoff

1. The 12-gram mask was not viable. After passages that share an 8-word sequence with the target are removed, zero of 1,101,140 supervised tokens fall inside a shared 12-word span. Before that filter there were 2,678 raw 12-gram hits. The mask was not trained.

2. The notes contain some of the target’s figures and not most of them. Of 842 visits with a money string or percentage, 486 (57.7%) have at least one of those strings in the four notes. The average share of those strings that appear in the notes is 16.1%. Median title-word overlap is 0.67. That cleared the predeclared 25% gate. It does not mean the notes can reconstruct the article.

3. Yes. Both arms reached step 60 from checkpoint 250 on the same 960 visits, order, seed, and optimizer. Arm A stopped once at step 35 and Arm B once at step 44 because host RAM fell under 1 GiB; both resumed and finished. Checkpoint 250’s hash is unchanged. Logged step losses average 2.0058 and 2.0050. The resumed Hugging Face aggregate is not that loss.

4. Arm B no longer shows Arm A’s clear style and perspective penalty when the notes are added at inference. Arm A’s P1-to-P2 confirmation intervals exclude zero in the worse direction (style +0.190 [+0.067, +0.325], perspective +0.231 [+0.087, +0.378]). Arm B’s matching intervals include zero. The primary comparison, Arm B minus Arm A under P2, is −0.138 [−0.287, −0.005] on full-draft style and −0.143 [−0.291, −0.004] on perspective. Both intervals exclude zero, both are wider than ±0.05, and the first-200-word style contrast is +0.012 [−0.119, +0.140]. That is not a practical style win.

5. No. Under the same notes, Arm B has more unmatched money strings than Arm A: +6.15 [+1.35, +13.56] per draft and +4.30 [+0.29, +9.15] per 1,000 words. Hypothetical prompts do not account for the gap. These are strings absent from the notes, not verified hallucinations.

6. No new arm beat checkpoint 250 on the original prompt by the 0.05 style margin. P0 full-draft style versus checkpoint 250 is −0.020 [−0.095, +0.051] for Arm A and −0.064 [−0.140, +0.010] for Arm B.

7. The restraint sentence alone is a small, model-specific shift. Checkpoint 250’s P0-to-P1 full-draft style change is +0.092 [+0.004, +0.183]. Arm A and Arm B include zero. The notes, not that sentence, are what move Arm A’s style and what Arm B stops reacting to.

8. Length can account for the full-draft style gap and does not confirm it. Arm B’s P2 median is 562 words against Arm A’s 334. The paired word difference includes zero overall and excludes zero on Dear SaaStr, where the style difference includes zero. First-200 and first-400 style intervals include zero.

9. Copying fell and unmatched money rose. On confirmation P2, 6 of 48 Arm A drafts and 6 of 48 checkpoint-250 drafts share a 12-gram with the notes (maxima 753 and 312). Arm B has 1 of 48, maximum 13. Medians are zero. The paired copy difference is −29.1 [−66.6, −4.4]. Arm A’s drop in unmatched money when notes appear is the lexical trace of those pasted figures.

10. Checkpoint 250 with the original one-line prompt remains the reference condition. Arm B is the continuation that copies less and does not take Arm A’s inference-time style hit, and it emits more unmatched money. Arm A is the continuation that still takes that hit and picks up note text. Neither replaces checkpoint 250.

11. No. Do not promote, merge, or deploy `0de09b39…747b` or `7296bd6d…063bb`.

12. Do not start a third trajectory from this result. A later experiment would have to change the training target so the loss depends on figures that are actually in the notes. Showing notes beside an unchanged article did not change the loss path. Leave the final 16+16 blog test unused.

13. Completed: mask rejection, groundability gate, 960 frozen visits, 72 frozen evaluation topics, both 60-step arms, 216 development and 432 confirmation generations, and the paired style, length, money, and copy analysis. Generation took about 4 hours 57 minutes and exited 0. The blind judge and the prompt-format ablation were not run.

**Verdict: No demonstrated improvement.**

Retrieval-conditioned continuation changed two behaviors: Arm B copies the notes less, and it does not show Arm A’s clear style penalty when notes are added at inference. The predeclared style rule is not met once length control is included, and unmatched money is higher. Checkpoint 250 stays.
