# Later preference data

This review does not build preference pairs. No chosen or rejected completion was generated, and no contrastive or DPO run was started.

After a person accepts a topic, that row can become one side of a matched pair in a later experiment:

- The prompt is the topic instruction already used for labeling: `Write a complete {LinkedIn post|X post} in the style of Jason Lemkin about: {topic}.`
- The chosen completion is the original author post, unchanged.
- The rejected completion would be a new generation from checkpoint 250, or from a later candidate, on that same prompt.

The match is the shared prompt. The authentic post is not rewritten to fit the generation, and the generation is not written during this review.

Rows rejected for an incorrect topic, answer leakage, missing context, or an unsuitable content type do not become preference prompts. A post that is authentic but has a bad topic stays in the original corpus as author text. It does not receive a generic replacement instruction. Only `accept_topic` in `human_decisions.jsonl` is eligible for a later pair.

A future preference experiment needs its own directory, its own manifest, and a fresh sample of generations. It should not reuse this review server to mint synthetic comparisons.
