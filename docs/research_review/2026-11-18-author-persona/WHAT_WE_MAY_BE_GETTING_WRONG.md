# What We May Be Getting Wrong

These are assumptions that can still be false after the runs already completed. Each one is a way the project can keep checkpoint 250 forever while a better author model remains available, or can discard a real gain because the score cannot see it.

## 1. We are treating a saturated surface distance as a test of authorial reasoning

October style distance is a z-score over function words, sentence length, punctuation, and digit density (`host_finetune/voice_distance.py`). Perspective distance adds "should," "but," and a SaaS lexicon. `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md` says the restoration does not prove the metric is valid for full-document persona. The blog-only epochs then used it as the promotion rule anyway.

The one-epoch and three-epoch runs lost little and gained little on that scale while citation behavior moved (`EXP-20261118-002`). It is possible the adapters differ in argument and anecdote in ways the z-score will never rank. It is also possible they do not differ, and the metric is right. The saved drafts have not been scored for unsupported specifics as a set, so we cannot tell which of those is true. Until that measurement exists, "no model beat checkpoint 250" means "no model beat it on this z-score."

## 2. We are calling title-to-article supervision "topic-conditioned style"

The user turn is the publication title or a generic social line (`instruction_for`, and the social strings quoted in `EXP-20261118-003`). The assistant turn is the article, including facts the title does not imply. That objective is reconstruction. Style is whatever is left over in the gradient. A model that memorizes how Lemkin opens a story about a company he did not name in the prompt will look on-voice and be factually unmoored. The held-out citation audit is what that objective looks like at inference (`EXP-20261117-008`). We have not trained the alternative, so we do not know how much of the "voice" is the reconstruction habit.

## 3. We are reading confounded non-wins as evidence the original mixture is the right mixture

Expanded social (`EXP-20261117-005`) changed the source count, the step count, and the cosine length together, and the new topics were automatic. Blog-only full corpus (`EXP-20261117-006`) changed token count, steps, and task mix, and its reference was contaminated until `EXP-20261117-008` rebuilt it. Raw-text transfer (`EXP-20261116-001`) changed the base model, the objective, and the template. The notes for those runs say this. The operational sentence in the handoff is still "keep checkpoint 250," and it is easy to hear that as "the 4,000-visit recipe won a fair tournament." It won a series of unequal matches. The seed-43 match is the one fair reproducibility check, and it was not a search.

## 4. We are letting blog token mass define a three-format product

Executed token-mean shares are 96.4% blog (`EXP-20261113-001`). LinkedIn and X are scored as if the model had been trained to write them. The training signal for those formats is a few percent of the loss plus a prompt that does not name the post. When a later run finally gave social posts more visits, the social drafts got worse, under labels and a schedule that also changed. The assumption that one adapter and one token-mean loss should serve essays, LinkedIn, and X is still an assumption. The failures are compatible with it being false, and also compatible with the social prompts being the whole problem. Those are different next experiments. We have been running the joint one.

## 5. We are treating "So I had" as a charming tic instead of a memorized prior

The phrase is rare in the targets (0.14% of tokens) and the EchoSign/Adobe cluster is not (6.2%, 82 complete articles, `EXP-20261114-001`). Checkpoint 250 produces the opening on prompts that do not mention the company. The base model does not. Removing it from openings and tweets did not remove it (`EXP-20261114-002`). The specified next cut, removing it from the complete articles, was not done. If that prior is a large part of what the style metric likes about "first person + anecdote," then suppressing it will look like a style regression and we will put it back. That would be optimizing the metric against the product goal of topic-conditioned writing.

## 6. We are one evaluation set away from overfitting the decision

The 32 validation prompts have now been used to watch several checkpoints and two epochs. The eight-prompt screen inside that family swung by more than 0.2 style distance across steps (`EXP-20261118-002`). The rule that sent step 429 rather than the screen's best step to the 32 was a good rule, and the 32 still include titles the project has stared at. The unused 16+16 test sample is the only blog set that has not been spent. Using it as a development playground, or not using it and instead declaring the method space exhausted, are both ways to be wrong. There is not enough evidence in the 32-prompt ties to decide that no conditioning change can matter.

## 7. We may be right that the implementation is fine, and still wrong about what to do next

The mask, the EOT attachment, and the token-mean denominator were checked in the training worker (`pilot_contract.py`, `worker.py`, `loss_normalization.json`). I do not think a hidden label bug is why later models lost. The dangerous assumption is the converse: that a correct loss implementation means more of that loss is the research program. Correct cross-entropy on an underdetermined target is a faithful optimizer of the wrong mapping.

## Where the evidence is not enough

Whether a human reader would prefer checkpoint 250 to the three-epoch adapter or the raw-text adapter is not known. The Qwen spot checks split evenly and were not the judge calibration. Whether extractive briefs will transfer to title-only prompts is unknown; that is why the recommended experiment scores both conditions and can refuse promotion. Whether LinkedIn can be learned at all from 458 posts is unknown. I would not bet the next month of GPU time on rank, DPO-from-rewrites, or a fourth epoch.
