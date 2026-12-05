# Remaining defects

The writing below uses the saved production-ceiling drafts: four blogs at 2,008 tokens, four LinkedIn posts at 551, and four X posts at 160. A scan of those twelve drafts found repeated 8-grams absent in the parent 24-draft file, one blog hashtag, one LinkedIn hashtag, one LinkedIn URL, and one X call to action with a URL. Hashtags are occasional. They are not the defect that blocks the model.

Ranked by how much they block a reliable author-persona generator:

1. **Specific claims are not tied to a source.** Finished blogs average about four number flags. The drafts name companies, dollar amounts, and first-person episodes. Nothing in the generation path checks them. Retrieval was off, by design, when checkpoint 250 was selected. Turning retrieval on would not make a first-person sentence true. Address with user-provided context or an optional retrieved excerpt that stays labeled unverified, plus a visible disclaimer. Do not fine-tune again to chase this. The expanded topic model and the contrastive rewrites both failed to separate voice from facts.

2. **A single X post is not a solved format.** Ninety-one tokens cuts three of four posts mid-sentence. One hundred sixty tokens still cuts two of four and runs long for this corpus, whose X median is 40 tokens and p95 is 90. Trimming the cut leaves a long post. A budget change cannot hit both a short authentic post and a finished sentence on this adapter. Keep X out of the default demo until the product accepts either a short incomplete risk or a longer-than-corpus post. That is an output contract, not another training objective.

3. **LinkedIn can still stop inside a list, and a natural ending can be a link.** One of four drafts at 551 tokens dies mid-list. One EOS draft ends on a title plus a short link, so the sentence-final gate fails even though generation stopped. The 551 ceiling already fixed the old 320-token cap for three of four. Trim does not apply to an EOS link. Leave the ceiling. Treat a trailing link as a finished post in the product, or strip only a dangling fragment after a length stop.

4. **Finished blogs sit farther from the author on this four-draft slice than the truncated 768-token blogs.** Style distance is 0.678 versus 0.567. The October comparison that selected checkpoint 250 is unchanged: the later expanded adapter was +0.034 farther, interval [+0.008, +0.060], driven by short LinkedIn posts, and perspective, task, and writing intervals included zero. Do not train to chase the development style number. The usable blog is the one that ends.

5. **The application still points at the older generation path.** `infer.py` loads the checkpoint-250 adapter and will not run if the file hash changes. The demo UI was not moved onto that command. Shipping the UI as it stands would skip the ceilings and the log.

Coherence on the finished blogs and on the LinkedIn posts that reach EOS is a complete sentence and a closing line. The coherence failures in the file are the token caps: mid-sentence blogs at 768, one mid-list LinkedIn post, and half of the 160-token X posts. Repetition is not showing up as repeated 8-grams. Perspective was not re-judged on these development drafts. The frozen October comparison did not show a later adapter improving it.
