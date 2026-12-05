# Synthesis

Development evidence from EXP-20261203-002. Nothing was installed. Pass 2 hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a` and step 735 hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43` still match. DEC-049 is unchanged. No human rating was collected.

The three new adapters are fresh LoRAs on the pinned base. X-only: 8,640 rows, 403,556 supervised tokens, 2,160 steps, 54.2 minutes. Matched long-form pair: 2,541 shared rows, 1,722,572 supervised tokens and 636 steps in each arm. Context-free took 52.5 minutes. Context-aware took 47.0 minutes. The aware messages are `render(optional_medium_payload(...))`. That payload is format guidance only. It does not contain required facts.

## 1. What did each historical training input actually look like?

Demonstrated. Recovered rows are in `ACTUAL_TRAINING_INPUT_EXAMPLES.md`. Original QLoRA is one undifferentiated style instruction with no medium field. Later files separate blogs, Dear SaaStr, openings, continuations, placeholder social prompts, and taxonomy social prompts. Coverage adds guidance, style, dense notes, and realization rows. One original row was labeled LinkedIn because the title mentions LinkedIn. That file has no medium field, so the label is a classifier artifact.

## 2. Which inference components were genuinely aligned with training?

Demonstrated for coverage. Context-free long-form tasks are A. Topic-conditioned X and LinkedIn match the about-slot shape, A, with a taxonomy-versus-request distribution difference. Placeholder X and LinkedIn are E: 8,591 and 539 rows. Medium guidance is C: about 95 percent of targets match the context-free sibling. Style, dense notes, realization, and required facts are E and C. Persona profiles, distractors, missing-information abstention, and graph propositions are D. The joined arm-L block is E.

## 3. Was the previous joint model trained to use the complete pipeline?

Demonstrated: no. DPO step 735 packed 735 of 740 pairs. Forty prompts carry supplied figures. The pass did not continue guidance, style, or dense notes as its main objective.

## 4. Can deliberate medium specialization outperform multitask training?

Demonstrated only on an 8-prompt development X panel, and only for completion and length. The final X specialist finished 8/8 and stayed within 280 characters, mean 150 characters, style distance 0.72. Step 735 finished 6/8, mean 116 characters, style distance 0.71. Pass 2 finished 2/8, platform 3/8, mean 429 characters, style distance 0.50. The base model finished 0/8. The step-1080 X checkpoint finished 5/8 and averaged 2,513 characters, so the last checkpoint is not interchangeable with the middle one. On blogs, the X specialist writes short posts, mean about 500 characters, style distance about 3.8, against about 0.64 for pass 2 and step 735. Long-form specialization raises blog completion relative to pass 2, and pass 2's four unfinished blogs are the four that hit the token ceiling. Style distance does not improve. This is not an independent-set result and no checkpoint was selected.

## 5. Does X benefit from an independent specialist?

Demonstrated on this development panel: the final X-only adapter finishes short posts more reliably than pass 2 and slightly more often than step 735, at a similar style distance to step 735. Confound: 1,034 coverage rows whose prompt string was a DEC-049 request were removed, and the panel has 8 prompts. Hypothesis: the same pattern would appear on a future unread set. That was not tested.

## 6. Does LinkedIn benefit from sharing training with X or long-form writing?

Demonstrated on 5 development prompts: no. The X specialist's LinkedIn drafts average 152 characters and finish 1/5. The long-form specialists run long, often past 3,000 characters. Step 735 finishes 5/5 at a mean of 812 characters. Pass 2 finishes 4/5 at a mean of 1,145. A LinkedIn-only or social-only run was not trained.

## 7. Does context-aligned training improve the effectiveness of supplemental context?

Demonstrated on 8 development blogs: no reliable gain. At step 636, context-free finishes 6/8 with or without the rendered guidance, and style distance moves from 0.73 to 0.85 when guidance is added. Context-aware finishes 8/8 without guidance and 7/8 with it. Style distance stays about 0.66. At step 318 the completion ranking is reversed. The guidance does not change the trained target, so this is not evidence about required-context use.

## 8. Does a context-trained model outperform a context-free model when both receive the same evidence?

Demonstrated for this optional guidance, not for evidence. With the same rendered guidance, step 636 finishes 6/8 context-free and 7/8 context-aware. The 50 percent checkpoints go the other way, 7/8 and 6/8. On the required-fact benchmark, neither new model uses a figure that is only in the fact contract: both are 0/16.

## 9. Can retrieval-aware training improve required-fact grounding?

Demonstrated: this training did not. The aware arm never saw required facts. When the counterfactual amount is in the user prompt, value recall is base 12/16, step 735 5/16, context-aware 4/16, context-free 2/16, and pass 2 1/16. Pass 2 also writes a forbidden original amount in 7 of 16. When the same amount is only in the rendered fact contract, recall is 0/16 for base, step 735, and both new models. Pass 2 is 3/16 by value, and the inspected matches are not clean uses: one is `$4 Billion` for a different company, and one attaches `$640.5M` to "cash per share." Value match is not entity-association match.

## 10. Can documented author-perspective fidelity be assessed automatically?

Unavailable. The amount checker is not a perspective test. No author-perspective block was trained. DEC-049 perspective stays indeterminate. No human rating exists.

## 11. Does an evidence-first pipeline justify its complexity?

Demonstrated for the checker, not for a repair pipeline. The checker catches a swapped, omitted, or invented amount on the 16 reference targets. The generators do not follow the fact contract, and no repair stage was run. The extra stages are not justified by these generations.

## 12. Should style-first and evidence-first writing use separate models?

Hypothesis. The audit shows the joint model was not trained on the evidence stack, and the new context-aware adapter still scores 0/16 when the fact is only in the contract. Separate training remains a reasonable next experiment. These results do not show that a separate evidence model writes better, because that model was not trained.

## 13. Did the full-text reassessment change the earlier blog conclusions?

Demonstrated as a supplemental reading. Five topic codes would change. One, dpo735 arm C `blog-2987604`, is an original joint success, so the supplemental code would make that blog count 18/30 rather than 19/30. The recorded 19/30 was not edited. Pass 2 `blog-2987606` repeats "Toast" for 1,614 words after an on-topic opening. It was already unfinished. The original ranking is not reversed.

## 14. What evaluator limitations remain?

Demonstrated. completion-assessment.v2 flags length, platform limits, and some unfinished endings. It left the altered amount and the contradiction marked finished in calibration. Dollar-value recall normalizes `$4B` and `$4 billion` and does not check which entity the number describes. The development panels have 8, 5, and 16 prompts. Topic codes on the new drafts were not re-read as a full qualitative pass. Qwen was not rerun. No human agreement was measured.

## 15. What additional training or evaluation is genuinely justified?

A required-fact curriculum whose targets change when the supplied figure changes, trained and scored with the same renderer, if grounding is the goal. A future evaluation that has not read its prompts. Another DPO campaign is not justified by these results. A LinkedIn-only run is not justified until there is enough reliable LinkedIn supervision and a larger panel. The 114-pair social DPO should not be repeated.

## 16. What new configuration should be considered for a future independent evaluation?

Keep pass 2 and step 735 as the frozen baselines. Add the final X-only adapter as an X candidate only, with the step-1080 length failure disclosed, and do not describe it as a blog or LinkedIn model. Do not enter the context-aware adapter as a grounding model. The 346 protected URLs stay unread. Do not reuse the 90 DEC-049 requests. Score X with the completion and 280-character rules, and score any future fact model with value match plus entity association.
