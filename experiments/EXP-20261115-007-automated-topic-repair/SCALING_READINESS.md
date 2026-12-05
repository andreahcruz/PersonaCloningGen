# Scaling readiness

The repair loop is resumable. `config/run_batch.py` skips review ids already present in `raw/batch_outcomes.jsonl`. A larger run would use the same rule on source ids, keep one row per family, skip validation and test families, and leave the author text unchanged. `style_suitable` follows the post. `topic_suitable` is true only for `AUTO_ACCEPT`. A rejected or abstained topic is not replaced with a generic instruction.

That workflow is not ready to run across the admitted train corpus.

On the 27 audited cases it did two things well. All 7 bad-content posts were rejected with no repair. None of the 7 bad original topics was accepted unchanged. It did not keep the known-good set intact: 7 of 13 audited good topics survived unchanged, 3 were abstained, and 3 were replaced by an unchecked rewrite. One accepted rewrite, "unnecessary strategist hire in startups," still states the conclusion.

On the 250-row batch, 131 accepts kept their topic and 38 accepts depend on an unaudited rewrite. Fifty-eight rows were abstained. There is no new human label for the 169 accepts, so this pass does not raise the earlier 92% observation into a training clearance.

## Cost if it were scaled anyway

This batch already had topics. It took 551 calls and 3,344 seconds.

| Pool | Posts | At 13.4 seconds each | Calls at 2.2 each |
| --- | ---: | ---: | ---: |
| This batch | 250 | 0.9 hours, measured 0.93 | 551, measured |
| Non-short eligible social posts | 1,654 | about 6 hours | about 3,600 |
| Topic-eligible social posts | 7,806 | about 29 hours | about 17,000 |
| All admitted-train social posts | 9,199 | about 34 hours | about 20,000 |

Posts that do not already have a topic need a generation call before this loop. The full corpus would also contain more content rejects and abstentions than this accept-heavy batch, so 13.4 seconds is a low estimate. None of those runs was started.

## If the 169 accepts were added to the blogs later

This is an exposure sketch, not a training file. The 1,640 ordinary blogs are 2,095,071 supervised tokens. Adding these 169 social accepts would make 1,809 documents and about 2,128,460 tokens. Blogs would still be about 98.4% of the tokens. Social text would be 33,389 tokens, under 2%, and below the 108,589 social tokens already in checkpoint 250. The file would leave 1 document after 113 updates of 16. Thirty-eight of the social topics would be unchecked rewrites.

That is smaller style coverage than checkpoint 250 and Design A, with a weaker label guarantee than a human-kept set. It is not a reason to train. Checkpoint 250 stays selected. Future selection still depends on author fidelity and perspective, with writing quality, adherence, copying, and completion as safeguards. Preference pairs stay a separate experiment.
