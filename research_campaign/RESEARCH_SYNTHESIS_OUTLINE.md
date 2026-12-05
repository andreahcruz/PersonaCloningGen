# Research synthesis outline

Each section names evidence that already exists. Missing teammate results are not filled in.

1. Research motivation. The project asks whether a QLoRA adapter and later literature methods can move full-article generations toward Jason Lemkin's blog voice. Style and perspective are the primary measurements. Factual grounding is secondary. October distances are stylometric. They do not establish beliefs or factual correctness.

2. Dataset construction and family splitting. The cleaned blog file has 3,466 URLs, dated through 2026-03-26. The family split assigns 2,094 train, 677 validation, and 676 test documents, in 1,947, 675, and 674 families. `SPLIT_LINEAGE_AUDIT.md` records that checkpoint 250's frozen validation and test prompt ids are absent from its execution file, while 16 validation group ids do appear in that file.

3. Original QLoRA baseline. Checkpoint 250 is the selected generator. Safetensors SHA-256 `11af8df6…`. Rank 16, alpha 32, dropout 0, seven Llama projections. The locked full-article contract is the one-line blog prompt, chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2008 new tokens, with retrieval and persona off.

4. Literature method taxonomy. The registry has 34 methods: 19 workstation and 15 teammate. The fidelity matrix separates implementation, training, generation movement, and independent validation. No method has an independent validation.

5. Fine-tuning experiments. Continued SFT on the 12 chosen DPO texts did not reproduce the DPO movement. Content-reverse SFT matched checkpoint 250's 24-title style at 0.622 and was farther on perspective. Liu's name-masked LoRA did not reduce name mentions and was farther than checkpoint 250 on short drafts. TinyStyler's 60-step author fine-tune was farther than the official rewriter on six short passages.

6. Retrieval experiments. Dense retrieval is an earlier negative style control. Eight-title BM25 notes made the content-reverse adapter farther on style, interval [+0.018, +0.239]. The email Panza method was not run.

7. Preference optimization. The 12-pair base-rejection DPO adapter is closer than checkpoint 250 on the reused 24 development titles: style −0.067 [−0.121, −0.023], perspective −0.142 [−0.225, −0.058]. Checkpoint-rejection and 32-pair follow-ups did not improve it. The panel was already used, so the result is not a promotion. ASTRAPOP's DPO update moved weights and left the greedy paraphrases matching the SFT drafts.

8. Activation steering. Full-strength content-matched Popp steering emptied a short draft. At λ 0.4 it no longer collapses and does not beat no steering. The predicted vector's 48-token style advantage becomes repetition at 192 tokens. Konen's λ 1.0 vector collapsed. These are not full-article scores.

9. Style-transfer architectures. EDITORS minus a random basis includes zero on full style. AuthorMix's two-author mix did not beat the base on four short paraphrases. Patel's attribute head does not separate authors. These scores stay in their own task.

10. Reward-model failure modes. ASTRAPOP's full Wegmann reward preferred fragments. Critique-Post-Edit used a prompted checkpoint-250 critic and the default `exp(log π)` off-policy ratio, not the released 14B GRM. On 24 titles every style and perspective interval includes zero.

11. Experimental ablations. EDITORS versus random versus ordinary bases. DPO versus continued SFT versus checkpoint 250. Popp versus zero, random, and unmatched directions. CPE hybrid versus ordinary PPO versus a refresh. The controls are what make the negative results interpretable.

12. Computational constraints. One 16 GB GPU. The released Critique-Post-Edit reward model was not downloaded. STAR and LUAR were not local. EncT5 was not trained. Runs were sequential. DPO's recorded peak was 11,721.6 MiB.

13. Positive and negative findings. The only full-article paired intervals that exclude zero in the closer direction are the 12-pair DPO contrasts on the reused development panel. Retrieval, steering, name masking, AuthorMix, RAFT's title application, and Critique-Post-Edit did not produce a selected replacement. Short-passage and probability scores are not ranked against those full-article numbers.

14. Limitations of adapted reproductions. Popp used Wegmann and one layer. Patel used a linear head. Panza's blog run is not the email paper. Liu did not use spaCy or LIMA. AuthorMix used two authors. Miralles OSST is a metric. None of these is a faithful end-to-end reproduction, and none is an independent validation.

15. Final model-selection protocol. `FINAL_EVALUATION_PROTOCOL.md`. It is not executed. Checkpoint 250 stays selected until that protocol has a legal panel and a later decision.

16. Future work. Admit an authored post-scrape corpus, or explicitly release a reserved panel in a new decision. Then run the locked comparison once. Import teammate packages only through the contract. Do not reopen workstation fine-tuning without a new question that the current evidence does not already answer.
