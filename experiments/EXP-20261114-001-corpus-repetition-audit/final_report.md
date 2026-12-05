# Corpus quality and repetitive persona behavior

Checkpoint 250 of the token-mean multi-task adapter remains the primary model. This audit did not train.

## What the finished runs showed

The relabel adapter writes in a Lemkin-like register but stops short and echoes length instructions. The token-mean adapter is the first one that regularly continues a full article. Its article style is closer to the author than the relabel adapter. Its weakness is the generic X and LinkedIn prompt: the same EchoSign opening, and lower task adherence on the blog drafts.

Square-root loss kept the full documents and shifted gradient weight toward shorter visits. Opening perspective moved away from the author, with a paired interval that excludes zero. That run does not replace checkpoint 250.

Topic-free social instructions kept every assistant target and changed only the 700 X and 300 LinkedIn instructions. Article style moved closer. Opening task adherence moved away, and the interval excludes zero. The generic LinkedIn answer still opened with the EchoSign story. That run does not replace checkpoint 250.

No further prompt-wording or loss-weight sweep is supported. Both have been tried once and failed the comparison with checkpoint 250.

## Where the repeated story comes from

"So I had" occurs in 4 source documents and 4,157 supervised tokens, 0.14% of the 2,986,457 trained tokens. It is not a stock opening of the social targets. The most common LinkedIn opening in the training plan occurs 3 times in 300 posts.

EchoSign or Adobe Sign occurs in 90 source documents and 171 of the 4,000 visits, 186,334 supervised tokens, 6.2% of the trained tokens. Eighty-two of those visits are complete articles. The phrase is authentic author material, concentrated in the long-form blogs, not a copied social template.

The base model and the relabel adapter do not open the generic LinkedIn prompt with "So I had". Checkpoint 250 does, on all six copies of that one prompt. On the six distinct LinkedIn topics already generated, checkpoint 250 still uses "So I had" in 4 of 6. The behavior is learned amplification under an underspecified prompt, not memorization of a repeated training opening.

## Long documents

1,600 of 1,642 eligible train blogs are complete-article visits. Articles are 68.6% of supervised tokens. The long tail was trained. Forty-two train blogs were never a complete article, the longest about 2,449 words, because the plan capped articles at 1,600.

Two exact duplicate pairs and five shared openings were found inside the train blogs. That is not a widespread duplicate problem. 919 of 1,642 train blogs end on sentence punctuation. The other 723 end on the cleaned source tail, including citations and related-link text. 144 of 1,642 have a "related" marker in the last 400 characters. Two train blogs are transcript-like. Those tails are real file endings, not cuts made by training.

274 blogs are seen three times: once as a full article, once as an opening, and once as a continuation. The opening visit ends at an interior end-of-turn. That is the repeated short exposure of the same documents.

## Next experiment, not started

One fresh token-mean adapter. Keep every complete article, including the EchoSign articles. Remove EchoSign and Adobe Sign documents from the opening, continuation, X, and LinkedIn visits only: 49 openings, 33 continuations, 3 LinkedIn posts, and 4 X posts. Replace each removed visit with a same-task document that does not contain those phrases and is not already used in that task. Keep the full text of every replacement. Do not change the loss, the blog article targets, the step count, or the October evaluator.

If the generic LinkedIn answer still opens with the EchoSign story, the complete articles are sufficient to teach it and should stay. If the story disappears and article style does not move away from checkpoint 250, the short repeated visits were the amplifier.
