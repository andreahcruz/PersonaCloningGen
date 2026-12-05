# Independent review handoff — 2026-11-18

Read-only review. No training, no weight change, no evaluator edit. Checkpoint 250 (`11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`) is still the retained adapter. Full writeups are in this directory.

## 1. Three strongest findings

**The training implementation that produced checkpoint 250 is doing what it claims.** Assistant-only labels, a single supervised `<|eot_id|>`, no target truncation, and token-mean loss over each 16-visit window are asserted in `experiments/EXP-20261111-010-multitask-training/config/worker.py` and `config/pilot_contract.py`. The executed file is 1,600 complete articles, 800 openings, 600 continuations, 700 X posts, and 300 LinkedIn posts. Blog tasks are 96.4% of the token-mean loss (`EXP-20261113-001` final report). Seed 43 reproduced the loss curve to within 0.010 at every logged step (`EXP-20261118-003`).

**That objective reconstructs articles from headlines, and the selector cannot see the damage.** Blog prompts are publication titles (`host_finetune/sft_chunk_utils.py`). Social prompts are two generic lines. On 80 held-out titles, checkpoint 250 and the all-blog adapter both emit tweet and `t.co` strings that are not in the prompted article (`EXP-20261117-008`). Style distance is a function-word and sentence-length z-score (`host_finetune/voice_distance.py`). One and three epochs of further blog SFT tied that z-score and moved citation and copy counts (`EXP-20261118-001`, `EXP-20261118-002`).

**The later losses are real and mostly confounded, so they do not crown the recipe.** More social visits hurt LinkedIn and X style under a longer schedule and automatic topics (`EXP-20261117-005`: LinkedIn +0.442, X +0.221). Raw-text adaptation on the base model transferred and was farther from the author by +0.368 (`EXP-20261116-001`), while also changing the objective and the template. Neutral rewrites were not valid negatives (`EXP-20261117-003`: 56 hard failures in 150 pairs). None of those is a clean test of "conditioning on supplied facts" or of "preference against this model's own continuation."

## 2. The bottleneck

We are optimizing underdetermined next-token loss and then accepting or rejecting adapters with a surface distance that saturates once the draft looks like a SaaStr paragraph. Extra epochs, extra blogs, and a second seed move the loss or the anecdotes and do not move the decision. The model can keep inventing specifics and stock openings ("So I had" on prompts that do not contain the story; `EXP-20261114-001`, `EXP-20261114-002`) while remaining the winner.

## 3. Three most promising improvements

1. **Extractive-brief conditioning.** Same authentic article as the target. User turn adds a deterministic list of numbers and names from that article. This is the first change aimed at the reconstruction failure. Not run.
2. **Put unsupported specifics and stock openings on the scorecard** for drafts already saved, and keep October style as a guardrail rather than the only primary. Cheap, and it stops another tie from being read as "no headroom."
3. **Hold out the 82 EchoSign/Adobe complete articles,** the complement of `EXP-20261114-002`, which showed that cleaning only the short visits does not remove the autobiographical opening.

Prefix-level preference against checkpoint 250's own continuations is the best preference idea left. It is not next, because the rewrite experiments failed and a new pair builder needs a stricter gate than we should invent in the same week as a new SFT.

## 4. Recommended next experiment

Two matched 60-step continuations from checkpoint 250 on the 1,829 train-only blogs, learning rate 1e-5. Arm A keeps the title. Arm B adds the extractive brief. That is the only difference. Validate on the existing 32 prompts. Spend the unused 16+16 blog test sample once, only if validation says brief-present invention fell and October style did not regress. Promote only if the test sample agrees, including against arm A, so "more steps" cannot win by itself. Details: `RECOMMENDED_NEXT_EXPERIMENT.md`. Do not start it until the scorer and the brief extractor are frozen.

## 5. Confirmed defects

No confirmed bug in assistant masking, the causal label shift, EOT supervision, or token-mean accumulation for the checkpoint-250 worker.

Confirmed footgun: `host_finetune/finetune.py` library defaults (sequence 512, packing preference, batch 2, accumulation 8, hardcoded seed 42) are not the executed recipe. Reproducing the adapter means the EXP-010 worker.

Design limits that are not mask bugs: opening targets still end in `<|eot_id|>` at an interior sentence; 723 of 1,642 train blogs do not end on sentence punctuation, and 144 have a related-link tail (`EXP-20261114-001`); validation loss is 16 short documents and flatlined near step 200. Gradient clipping at 0.3 was observed at the ceiling on one logged step and was not audited for the whole run.

## 6. Where this review disagrees with the standing conclusions

The handoff is right to keep checkpoint 250 as the deployed weights. It is wrong if it is read as "the 4,000-visit, 250-step recipe is optimal." Seed reproduction showed stability. The blog epochs showed that more of the same loss does not move this metric. They did not search the conditioning.

`docs/research_audit/RECOMMENDED_ROADMAP.md` (2026-11-14) treated joint token-mean SFT as the failure mode described by StyleAdaptedLM and recommended an article-first reorder. That reorder was then run (`EXP-20261114-003`) and did not win. The joint recipe is also why full articles exist at all, relative to the relabel adapter. I do not recommend another schedule shuffle.

The contrastive writeups are right that those negatives were unusable. They do not show that every preference method is unusable. Title-versus-full-article pairs (`EXP-20261115-008`) were the wrong pair. Prefix-versus-model-continuation pairs were not built.

I do not agree that training on all remaining authentic posts is the way to get factual restraint. Full-corpus blog SFT did not reduce invented citation strings. More unconditioned targets add facts to imitate.

I do not agree that the October evaluator should be edited in place. I do agree that using it as the sole promotion metric is now the main reason a better model could be thrown out, or a worse one kept.

## Evidence map

| Claim | Source |
| --- | --- |
| Visit counts and worker checks | `EXP-20261111-010` `execution_dataset.jsonl`, `config/worker.py`, `config/pilot_contract.py` |
| 96.4% blog token share | `EXP-20261113-001/final_report.md` |
| Seed-43 loss match | `EXP-20261118-003/TRAINING_TRAJECTORY_COMPARISON.md` |
| Title and generic social prompts | `host_finetune/sft_chunk_utils.py`, `EXP-20261118-003/MULTIFORMAT_VALIDATION.md` |
| Invented links on held-out titles | `EXP-20261117-008/FABRICATED_CITATION_AUDIT.md` |
| Epochs tie on style, citations move | `EXP-20261118-002/FINAL_MODEL_COMPARISON.md` |
| Social upweight hurts LinkedIn/X | `EXP-20261117-005/FROZEN_EVALUATION.md` |
| Raw-text transfer loses style | `EXP-20261116-001/notes.md` |
| Rewrite negatives fail | `EXP-20261117-003/notes.md` |
| Stock opening survives auxiliary cleanup | `EXP-20261114-001/final_report.md`, `EXP-20261114-002/final_report.md` |
| Style feature definition | `host_finetune/voice_distance.py`, `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md` |
