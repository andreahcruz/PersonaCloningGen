# Adaptation decisions

No training was run. The active adapter remains multitask DPO pass 2, directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Any later run starts from a preserved copy of that directory and does not overwrite it. Do not start another DPO campaign.

The development titles used in EXP-20261201-001 and EXP-20261201-002, the consumed 64-title panel, and the 376 reserved families are excluded from training rows, retrieval used to build those rows, and validation. Execution-file validation rows that pass 2 already saw are non-independent if they are reused. October social validation and test text has not been loaded and is not a selection set for this decision.

## A. Topic-conditioned social SFT

Justified as a proposal. Not solved by prompting.

The length sentence stopped three old X posts and none of the two fresh ones. Posts that did stop were still several times the training median, and some left the requested topic. LinkedIn length guidance did not shorten the posts. The historical placeholder can stop, and it does not carry the user's topic. The remaining problem is topic following, length, and stopping together.

If authorized, the supervised targets are the authentic X and LinkedIn posts. Preservation rows keep the historical placeholder prompt so the short stop is not forgotten. Topic-conditioned rows are added only where the topic string is independent of the target body. Do not summarize the target to invent its topic, and do not take the topic from the first sentence of the post that the model is asked to write. A blog title may be used as the topic only when that title is a separate field and is not a span of the social target. Rows with no independent topic stay on the placeholder. Sampling inside this task is about half placeholder preservation and half independent-topic instructions. Sequence length starts at 2,048. Learning rate starts at 5e-7 and is not raised. A few hundred steps, batch size 1. Stop if the untouched pass-2 adapter wins the matched comparison on historical-blog style by 0.05 or more, if fresh topic-conditioned X posts get longer than the pass-2 length-sentence baseline, or if the run spills memory.

## B. Context-conditioned SFT

Justified as a separate proposal. The missing evidence from the last campaign is no longer missing.

Compact user figures were present in the system message and, on the matched control, in the user message. The instruction said to use them or to say they were missing. No relevant draft contained the full figure set, none admitted the figures were missing, and the drafts invented other numbers instead. Distractors were not copied. Retrieval and the system role are not the explanation.

Targets remain authentic posts. Relevant context is a short excerpt from a different train-owned group that does not share an 8-word span with the target. Irrelevant context is an excerpt from an unrelated group, with the same authentic target, so the model is not rewarded for using it. Missing-context rows use the authentic target and no excerpt. Do not train on hypothetical facts that are not in the target. Include blog preservation rows with the historical instruction and no context, because fine-tuning alone is the blog behavior to keep. Same sequence length, learning rate, step budget, and stop rules as above, plus a stop if a held-out context row still misses a required string that was packed in the prompt.

## C. Mixed multitask SFT

Justified only as one run if both A and B are authorized. It is not a reason to do both jobs inside a DPO campaign.

A single mixture can be about 40 percent historical blog, opening, and continuation preservation, 30 percent social placeholder plus independent-topic social rows, and 30 percent relevant, irrelevant, and missing context. The comparison is still against the untouched pass-2 adapter on the same prompts: ordinary blogs, topic-conditioned X and LinkedIn, and a repeated form of the supplied-figure test. Validation material from this development panel is non-independent. October social reserves stay unread until a later protocol says otherwise.

The next phase should be one bounded supervised run of the mixed mixture, or A alone if only one capability is authorized. It should not be a final architecture freeze or an independent evaluation. Freezing now would lock in a generator that does not use supplied figures and does not reliably finish a topic-conditioned X post.
