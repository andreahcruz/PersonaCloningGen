# Master experiment results

This ledger records the workstation experiments that decide the locked comparison. Short-passage distances, probability scores, and full-article style distances are not ranked against each other. "Generation improvement" means a paired or controlled difference on the task that experiment actually ran. None of these improvements is independently validated.

## Checkpoint 250

Question: which QLoRA checkpoint to keep for full-article blog generation. Method: multitask QLoRA on the train side of the family split. Adapter file SHA-256 `11af8df6…`. The October selection used retrieval off. Conclusion: still the selected generator. Implementation and training succeeded. Independent validation of later alternatives has not been run.

## EXP-20261124-001 authentic-article DPO

Question: does preference toward 12 authentic articles, against base-model rejections, move full-article style and perspective. Training: beta 0.1, 24 steps, learning rate 5e-6, sequences truncated to 896, prompt tokens excluded. Directory hash `bb8f1530…`. Peak memory 11,721.6 MiB. Control: continued SFT on the chosen texts, and unchanged checkpoint 250. Evaluation: 24 development titles, which had already been used.

DPO minus checkpoint 250: full style −0.067 [−0.121, −0.023]; first-200 style −0.025 [−0.073, +0.023]; perspective −0.142 [−0.225, −0.058]. DPO minus continued SFT: full style −0.159 [−0.268, −0.054]; perspective −0.222 [−0.337, −0.112]. Continued SFT does not reproduce the movement.

Implementation: yes. Training: yes. Generation improvement: yes, on a reused development panel. Independent validation: no. The result is not a promotion.

## EXP-20261125-001 and EXP-20261125-002

Question: does changing the rejection source, or expanding to 32 pairs, improve the 12-pair adapter. Both trained. Neither replaced it. Directory hashes `e04518ac…` and `a0223737…`. This is a negative follow-up on the same development panel, not a failure to implement DPO.

## EXP-20261122-005 content-reverse and title continuation

Question: does reverse-instruction or title-only continuation beat checkpoint 250. Training succeeded on 1,658 documents for 104 steps. On 24 development titles, content and checkpoint 250 both have full style 0.622. Content perspective is 0.602 versus 0.452. Title style is 0.641. Implementation and training succeeded. Full-article style did not improve. Confirmation was not opened.

## EXP-20261125-020 blog retrieval

Question: does adding train-only BM25 notes to those adapters reproduce the Panza combination in the blog domain. No new training. Eight development titles. Content-plus-notes style difference +0.129 [+0.018, +0.239], which is farther. The email method was not implemented because no email archive was available. That absence is not a negative email result.

## EXP-20261125-016 Critique-Post-Edit

Question: do the three saved adapters improve the 24-title panel. No new training. Hybrid, PPO, and refresh style differences versus checkpoint 250 all have intervals that include zero. The same is true for perspective. The four-title hybrid perspective gain does not persist. Implementation and the short training updates succeeded. A generation improvement was not shown. The missing 14B reward model is an incomplete component, not a negative result for that reward model.

## EXP-20261125-017 Popp

Question: does content-matched or predicted steering change generation once strength is calibrated. The predictor and hypernetwork were fit to four Lemkin texts. Calibration on train prompts froze λ at 0.4. On four 192-token drafts, matched steering style is 3.061 versus 2.813 with no steering. The predicted vector is repetitive. Implementation and the short training succeeded. A usable generation improvement was not shown. The 48-token style number is a different budget and is not a full-article result.

## EXP-20261125-012 Liu

Question: does masking person names during LoRA training change short drafts. Both adapters trained. Masked and ordinary 128-token style are 2.728 and 2.726, against checkpoint 250 at 1.062. Name mentions did not fall. Implementation and training succeeded. Generation did not improve. Archived as a bounded negative adaptation.

## EXP-20261123-009 EDITORS

Question: does a learned style basis beat a random basis on full articles. Training succeeded. EDITORS minus random full style −0.014 [−0.084, +0.060]. An interval that includes zero is not evidence the two bases are the same. Not a selected replacement.

## EXP-20261125-006 ASTRAPOP

Question: does SFT followed by reward-ranked DPO change short paraphrases. The full reward preferred fragments and was rejected as a reward, which is a reward failure rather than a claim that the paper cannot work. The toward-only run trained. Sixteen greedy outputs match the SFT drafts. No generation improvement over SFT.

## EXP-20261125-008 RAFT

Question: do the sentence-trained notes help full-article titles. The sentence oracle separated gold from distractors. On four titles, RAFT style is 1.322 versus checkpoint 250 at 0.604 without notes and 0.781 with the same notes. The application is farther. It is not an independent test.

## EXP-20261125-009 AuthorMix

Question: can signed mixing of two author adapters help short paraphrases. Training succeeded. Learned mix style 3.501 versus base 2.824 on four paraphrases. Not the ten-author paper, and not a generation improvement.

## EXP-20261125-003 TinyStyler

Question: does an author fine-tune beat the official rewriter on short passages. The fine-tune trained for 60 steps. Six-passage style 2.555 versus official 1.634. The fine-tune is farther. Those numbers are not full-article checkpoint-250 scores.

## EXP-20261125-018 Patel and EXP-20261125-019 Miralles

Patel asks whether six attribute probabilities separate style. The repeat head trains. Every held-out probability rounds to 0. That is a representation result, not a generation result. Miralles asks whether a token-probability score ranks authors. On one pair, nOSST-ZS ranks a second Lemkin passage above Twain, while October style and Wegmann cosine do not agree. OSST is an exploratory metric. It was not trained as a generator.

## What is not a negative effectiveness result

CharLoRA's composition check, the missing Critique-Post-Edit GRM download, the missing Panza email archive, the missing EncT5 and STAR checkpoints, and the Popp hypernetwork gradient are incomplete components or mechanism checks. They are recorded in the fidelity matrix as not imported or not a generation result.
