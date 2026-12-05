# Instruction construction

Source: the 1,829 complete train articles already admitted in `experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl`. Bodies and order come from that experiment's `FROZEN_TRAINING_MANIFEST.jsonl` rows with `task: complete_article`. Openings and continuations are not extra visits. One exposure is one full article.

No validation or test body was read while writing an instruction. No local model proposed labels.

## Control

`Write a blog post in the style of Jason Lemkin about: {title}`

## Treatment

Five lines, in this order:

- Topic: the publication title.
- Audience: a closed label from the title only. `Dear SaaStr` or the word "founder" maps to "SaaS founders". A VC or investor title maps to "investors". An employee title maps to "employees". Otherwise "unspecified".
- Central argument: a task sentence whose only article-specific words are the title. A question title says to answer that question. A how-to, why, or comparison title uses the matching closed verb. Every other title says to explain the claim stated in the title.
- Structure: a closed sentence chosen from counts, not from quoted text. A question title, two or more numbered points, a contrast cue (`but`, `however`, `instead`, `rather`) with or without an advice cue, or otherwise a situation-then-recommendation.
- Tradeoff, only when a contrast cue is present: "A contrast is present in the article. Include that tradeoff, and do not add a new one." The line does not name the two sides.

The target in both arms is the unchanged article. An article that fails the leakage check, the family check, or the 16,384-token capacity check is removed from both arms.

## What this builder does not do

It does not paraphrase the body. A body paraphrase would either quote the article or invent a thesis. The central argument is therefore a title task, and the article-specific signal beyond the title is the closed structure label and the contrast flag. That is weaker than a human thesis sentence. It does not misstate a body argument, because it does not state one.
