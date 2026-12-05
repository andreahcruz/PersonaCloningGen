# Completion-preference plan

This is a proposal. No pairs were built and no adapter was trained. It should follow the 2,048-token comparison, not replace it. The teacher-forced probe already shows the current adapters lowering the end-of-turn token at finished endings and, more strongly, in the middle of a document. A completion objective has to be checked against that effect rather than assumed to fix it.

Use only text that is already in the training pairs or the cleaned source those pairs match. Do not annotate by hand. Keep beta, the learning rate, and the loss fixed. Require the chosen article to fit in the context ceiling. At 896 that requirement fails for four original articles, and the cut deletes the stop-token contrast the construction is trying to create.

## A. Finished article against an unfinished base generation

Chosen: the authentic article, with the end-of-turn token, and only when the article fits. Rejected: an existing base generation that is not sentence-final, also with the end-of-turn token, so the unfinished text is an explicit stop. Five of the twelve original base rejections are sentence-final. Those are the natural-ending control, not the unfinished rejected set: a pair that prefers one finished text over another finished text keeps a stop on both sides. The unfinished rejected strings are shorter than the articles, so the summed log probability can prefer the chosen side because it is longer. Report that separately from a per-token margin.

## B. Finished article against its own mid-sentence prefix

Chosen: the full authentic article and its end-of-turn token. Rejected: a prefix of that same article cut at a token that is not a sentence boundary, then an end-of-turn token. The prefix is shared, so the contrast is the ending rather than the topic. Do not cut at the six endings already classified as a colon, a link, a short closer, or a quote. Do not use `blog:929` as an unfinished example; its visible ending is a period followed by a format character. Skip an article if the ceiling would cut the chosen ending.

Control against endless generation: a second rejected string that continues past a real sentence boundary inside the same article, with the end-of-turn token delayed until after that extra sentence. The chosen string stops at the earlier boundary. That pair prefers a finished stop over continuing. Without it, every rejected stop sits on a fragment and the update can only discourage stopping.

## C. Finished generation against an earlier cut of itself

Chosen: an existing base or checkpoint-250 rejection that is sentence-final and fits. Rejected: the same generation cut mid-sentence, with an end-of-turn token. This set is small because only some stored rejections are sentence-final, and development drafts are not eligible. The same endless-generation control as in B applies: one rejected variant continues past the sentence instead of stopping there.

## Three-way comparison, later

When a construction is frozen, train three adapters from checkpoint 250 for the same number of steps: the original style pairs, the completion pairs alone, and the two sets concatenated. Score the development titles for style and for sentence-final completion off the token cap. Do not interpret a larger summed margin as better completion. Do not run this until the 2,048 length comparison has shown whether the missing endings were mostly the context cut.
