# Contrastive and preference learning, later

No preference pairs were generated and no preference training was run. This is the condition under which a later comparison would be worth designing.

Checkpoint 250 already writes closer to the author profile than the October relabel adapter, and it misses authentic length, short-form topic adherence, and some writing-quality comparisons. A preference stage on top of the current data would be optimizing a policy that has not yet been given complete documents and true social topics. Run it only after the full-document supervised comparison has a result.

## Pairs

A pair is one request and two completions.

- The request is the prompt contract: format, topic, and an angle only when one was supplied. The same request is used for both completions.
- The preferred completion is the author’s own document. Blogs use the publication title as the topic. X and LinkedIn use a reviewed label, and abstained posts are not pairs.
- The other completion is a new generation from the supervised adapter that won the full-document comparison, using that same request, the production ceiling for the format, and a recorded seed. Stored panel answers are not pairs. They were produced under different budgets and, for social posts, under generic topics.

The author’s text is preferred because it is the writing the project is trying to reproduce, not because a judge scored it higher.

## Keeping the comparison about style

Match format by construction: an X post is never paired with a blog. Match topic by using the request that was paired with that author document. Match length by truncation rules that do not rewrite either text:

- If the model hits the ceiling, the pair is marked capped and held out of the first training file. A capped completion differs in length because generation stopped, and a preference learner will treat that accident as a style signal.
- If both texts end on their own, keep the pair only when the model’s word count is inside the authentic P25–P90 band for that format. P90 rather than P75 leaves room for the longer training articles. Pairs outside the band can be studied as length errors. They should not teach the preference update that “shorter” or “longer” means “more like the author.”

Author fidelity is the token-level and rhetorical match to the source document: vocabulary, sentence shape, and the move the author actually makes. General writing quality is whether a reader finds the draft clear. Those come apart. The October relabel drafts are shorter and, on blogs, scored as cleaner writing while sitting farther from the author profile. A preference file that rewards the judge’s writing score will train the adapter toward that other objective.

## Labels that are not the author’s

Do not build pairs from model-written “better” and “worse” drafts. Do not ask the October judge to pick the winner and then train on that pick. The judge is `qwen2.5:14b` under `october-2026.v1`, and it is already the instrument used to compare systems. Training on its preferences makes the selection metric and the training signal the same function.

The social topic labels are instructions, not preferred completions. A bad topic makes a bad pair because the author’s post then answers a different request. Abstained and low-agreement labels stay out.

## When the experiment is justified

All of the following should already be true:

- A full-document supervised run has been scored against checkpoint 250 on the frozen suite, with the auxiliary-task change isolated from topic relabeling.
- Style has not regressed beyond the pre-registered guardrail, or the regression is small enough that the user still wants this adapter as the preference policy.
- Completion and copy-failure guardrails hold at the production ceilings, not only at 768 / 320 / 160.
- The social label audit has an accepted reliable subset large enough to form pairs without using validation or test families.
- Held-out pairs exist that are not in the preference training file and are not scored by a new metric invented for the training reward.

The first preference method to consider is a direct comparison of author text against the supervised model’s own capped-excluded drafts (DPO or a simple reranker). Contrastive representation learning is a different hypothesis, about the embedding of style rather than the next-token policy, and it needs its own pair definition. Neither starts until the supervised baseline above exists.

The training preference signal and the final selection score stay different. Selection remains `october-2026.v1` on the frozen suite, plus the production-ceiling completion counts. The preference loss never sees that judge’s scalar as a reward.
