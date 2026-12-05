# Social preference quality audit

This audit covers the pairs in `SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl`. It is a development review of the training text. It is not an independent human evaluation.

## What was allowed in

The pool was the existing topic-conditioned curriculum: 1,318 X rows and 200 LinkedIn rows. Frozen evaluation groups were removed. The 7,012 unanchored X posts were not labeled. No new labeling campaign was run.

A chosen post had to be one of 128 claims read from that pool. The instruction is a paraphrase of the point the post actually makes. It names the question. It does not paste the post's argument or its opening wording. Confirmation requests, the screen subjects, and the fresh development requests were blocked as near-duplicate prompts. Four duplicate families were dropped. Ten further AI-adoption claims were held out by a cap of 16 pairs on one topic.

Authentic text was not treated as automatically preferable. A post that only mentioned a topic word was not used as the chosen answer.

## What was rejected

| Check | Result |
| --- | --- |
| Constructed pairs | 114 |
| Packed inside 2,048 tokens | 114 |
| Packing exclusions | none |
| Category E, perspective conflict | not constructed |
| Model-generated negatives | none |

Category E was not constructed. The eligible posts did not give a reliable pair of contradictory author positions on the same question without inventing a stance. The campaign does not teach one universal position.

Rejected responses are of three kinds:

- Authentic hard negatives. Category A is a neighboring topic. Category D is the same topic but a different point, often with shared vocabulary. Category C is an author-characteristic promotion, job post, or event note when the instruction does not ask for one.
- Controlled corruptions. Category F repeats the first half of three short X posts and keeps the original token count. There are three of these. They are not shortening pairs.
- Category B. Sixteen titles or headlines of similar character length. This defect is capped and reported on its own in the length report. The chosen side is still a substantive answer to the same instruction.

No rejected response is the same text as the chosen response. Another verified claim is not used as a rejected answer, so the curriculum does not punish a post that is the preferred answer to a different pair.

## Representative review

The reviewed sample supports the labels:

- Board ownership: the chosen post says the CEO owns the mistake after board advice. The rejected post is a venture-show announcement.
- Cap-table advice: the chosen post says existing investors give biased fundraising advice. The rejected post is a hiring announcement.
- General-model risk: the chosen post says customers are doing the work inside a general model. The rejected post is about whether the operator needs to be technical.
- Customer success: the chosen post says the team should make customers happy rather than push an unwanted purchase. The rejected post is about cancellation by deal size.
- Cold email: the chosen post says the email has to sell the deal by itself. The rejected post is about an SDR using private product data.
- Repetition: the rejected X post repeats its opening and does not finish the point.

One limitation remains. The review is one reading of the excerpts and the pair sample, not a second reviewer. A neighboring post can still be fluent and on a related business subject. That is the intended hard negative. It is not a claim that every authentic sentence was scored by an outside reader.

## Length

On the 95 main topic pairs, the median absolute character gap is 2 and the median character ratio is 1.01. Rejected answers are shorter in 38.9% of those pairs, longer in 36.8%, and the same length in 24.2%. Both sides are inside the platform limit in every pair. A model cannot solve the main comparisons by preferring the shorter answer.

The title pairs were also held to the same length tolerance. They are few, and they remain the category where the surface form, not only the length, carries the defect.
