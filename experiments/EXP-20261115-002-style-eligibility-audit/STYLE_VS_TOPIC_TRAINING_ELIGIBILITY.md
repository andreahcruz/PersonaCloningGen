# Style supervision and topic-conditioned supervision

This is a reading rule for later labeling. The labeler was not changed. No bulk labeling was run. No frozen dataset was edited. Checkpoint 250 and Design A’s execution file were not edited.

The question is which authentic author-written records are useful for stylistic adaptation, including records that cannot be given a reliable topic.

## Three decisions

Apply them in this order. A post can be yes for style and no for topic.

1. **Style supervision.** Keep the record when the target is Jason Lemkin’s own prose, the thought is complete enough to imitate, and the text is not a pointer, a title card, a job ad, a ticket line, or a speaker schedule. A reliable topic is not required. Short is allowed.

2. **Topic-conditioned generation.** Keep the record when decision 1 is yes and a reader can name a subject a user might type, without using the post’s conclusion, numbers, or punch line as the instruction. Blogs already have titles. Social posts do not.

3. **Neither.** Drop the record when the prose is not his, the body is only a link or a caption for missing context, or the body is a promotion, event listing, or job advertisement that the product is not being asked to learn as a genre. Those promotional posts can be held in a separate, explicit invitation set later. They are not ordinary style data and they are not ordinary topic data.

## Short posts and missing topics

A short meaningful post should be retained for style learning when a reliable topic cannot be inferred.

`x:8455` is nine words: “How did you find your first VP of Sales?” The topic happens to be inferable, and the value for adaptation is the question in his voice. `x:995`, “Shopify crushes again / What’s your excuse?”, is useful style with a thin topic. `x:1049`, “I love Replie. But do you gotta ask.”, is the same. `linkedin:1197` is 21 words and is useful for both. `x:11405`, “Oy” plus a `t.co` link, is short and is not useful, because there is no prose to learn.

Length is not the quality test. Completeness of the thought is.

## The current floors

The X floor of 12 words and the LinkedIn floor of 50 words run before labeling. They are not quality judgments. They do remove useful style examples.

Recounted from the cleaned files, with the same whitespace count as `EXP-20261114-005`:

| Population | Count | Where it was counted |
|---|---:|---|
| Cleaned blogs, all at or above 50 words | 3,466 | `EXP-20261114-005` length audit, unchanged |
| Cleaned LinkedIn rows | 2,006 | same |
| LinkedIn rows under 50 words | 1,197 | same count, recounted here |
| LinkedIn rows of 20–49 words | 846 | this recount’s word histogram |
| LinkedIn rows of 5–19 words | 351 | this recount’s word histogram |
| Eligible LinkedIn rows, 50 words or more | 809 | `EXP-20261114-005` |
| Cleaned X rows | 24,277 | same |
| X rows under 12 words | 4,317 | same count, recounted here |
| X rows of 8–11 words | 2,821 | this recount’s word histogram |
| X rows of 2–3 words | 189 | this recount’s word histogram |
| Eligible X rows, 12 words or more | 19,960 | `EXP-20261114-005` |
| Admitted training blogs / LinkedIn / X | 1,642 / 458 / 8,741 | `EXP-20261114-005` |

Among the below-floor rows, authorship from the existing attribution function is: X, 3,158 confirmed target author, 1,158 target author mentioning someone else, 1 third party; LinkedIn, 838 confirmed, 339 mentioning someone else, 20 third party. None of those 5,514 cleaned lines has a row in the repaired split assignment file, so they have no family id and no train/validation/test label.

This audit did not hand-read all 4,317 X posts or all 1,197 LinkedIn posts, so it does not report a count of “style-suitable short posts.” The quoted samples show both sides. On X, `x:8455`, `x:9634`, `x:995`, and `x:1049` are style examples the floor drops, while `x:5554`, `x:11405`, and `x:16022` are pointers and ads the floor also drops. On LinkedIn, `linkedin:988` (49 words), `linkedin:1586` (41), `linkedin:1533` (45), `linkedin:1197` (21), and `linkedin:810` (31) are finished author prose. `linkedin:1951`, `linkedin:1880`, and `linkedin:1955` are a teaser, a keyword list, and a discount line.

The 12-word X rule is the less damaging of the two, because many of the 4,317 rows are captions, and because eligible X posts are already short (median 22 words). It still cuts one-line opinions that sit at 9–11 words. The 50-word LinkedIn rule cuts a band of 20–49 word arguments, 846 posts, that are the same kind of writing as the admitted short LinkedIn quartile. Eligible LinkedIn p25 is 69 words. Fifty is not a natural break in that distribution.

## Label acceptance rubric

Use this on posts that have already passed authorship and split checks. Do not use the word floor as a step in the rubric.

Accept a **style** example when all of these hold:

- The body is the author’s prose, not a quoted title alone and not a URL with a one-word reaction.
- A reader can tell what claim, question, or scene the post is, even if no durable topic name exists.
- The post is not a job ad, ticket or discount line, speaker list, or “come to SaaStr” schedule. Length does not cure this. `fresh-x-038` is 388 words and is still a schedule.
- Missing context fails the post. “Oy” plus a link, “so many folks don’t do this,” and “here are the 10 things” without the things fail. “How did you find your first VP of Sales?” does not.

Accept a **topic** example only when the style checks hold and all of these hold:

- The topic names the subject. “Toxic employees” and “migration fee impact on vendor switch” pass. “Sales and marketing strategies,” “digital marketing strategies,” “traffic,” “personal journey,” and “SaaS business challenges” fail.
- The topic does not reverse the post. `linkedin-017` fails because the angle says to delegate the commercial roles the author says he cannot delegate. A corrected topic has to preserve that distinction.
- The topic does not smuggle the answer. No angle on a post under 40 words. No angle that restates the post, including `x-014` and `x-046`. No angle that copies a statistic the post is saving for the body, including the 85% and 47% in `fresh-x-088`.
- Company names and public figures that the author uses as the subject may stay in the topic. The post’s metric block may not.
- If no topic survives those checks, keep the post for style and do not invent one. That is the correct outcome for a meaningful post whose subject is only a mood or a question, and it is the outcome the labeler missed on `x-010`, `x-050`, `x-075`, `x-080`, `x-091`, and `fresh-x-015`.

Reject for **both** uses when:

- The body is a link, a title plus a link, or a Quora “my answer to” line. `x-004`, `x-070`, and `fresh-x-080` are the pattern. A readable question in the link text is still a pointer.
- The body is a promotion, event listing, or job ad, even when the topic string is accurate. `linkedin-025`, `linkedin-061`, `fresh-x-038`, `fresh-x-088`, and `fresh-linkedin-002` are the pattern.
- The author cannot be tied to the account by the existing attribution rule.

Record the decision as three fields, not one `reliable` bit: `style_accept`, `topic_accept`, and `reject_reason` from a fixed list (`pointer`, `missing_context`, `promotion`, `vague_topic`, `stance_conflict`, `answer_leak`, `not_author`). The model’s `reliable: true` is not the acceptance decision. It was true on `linkedin-017` and on the RevenueCat job ad.

The prior usable counts stay what the phase-1 audit already published: about 54 rerun X topics and 81 rerun LinkedIn topics after the manual holdouts, and about 38 and 86 on the fresh sample. Those are review notes. They are not a training file. This rubric does not turn them into one, and it does not authorize a bulk relabel.
