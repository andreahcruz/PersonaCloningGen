# Fresh validation

The sample was drawn after the prompt and the classifier were frozen. Seed 401, up to 4 admitted-train posts per platform per content class. Exclusions are the three EXP-20261114-005 label files, the EXP-20261115-003 regression and fresh files, and `raw/dev_spotcheck.jsonl`. The protocol is `config/validation_protocol.json`. Nothing in this file was used to edit the labeler.

`FRESH_V4_LABELS.jsonl`, SHA-256 `faadb8080e95384db6c38cf628ae41929c6ee6ea3423dc61fc39f159a2f3a9c8`. 51 rows, 26 sent to the model, 23 topics accepted. Two X pairs are duplicate members of a family already in the train split (`x:19184` with `x:19091`, and `x:3599` with `x:3545`), so the sample has 49 distinct families.

The pass rule, written before these labels, blocks bulk labeling if any accepted topic is an ad, a job ad, an event listing, or a link pointer; if any accepted topic reverses the stance; or if any accepted topic is only a slogan or states the conclusion. Incorrect abstentions are reported and block deployment when the accepts are also unsafe.

## Classification

The 25 rows that were not topic-eligible received no topic. The event listings, signup posts, webinars, Quora pointers, and title-plus-link posts in the sample are in that group. Two rows were labeled job ads and are not job ads. Both are versions of the "five changes you can make today" advice post, and both contain the phrase "open role":

- `holdout-linkedin-job_ad-01`, `linkedin:962`.
- `holdout-x-job_ad-04`, `x:2087`.

Those two are false rejections. They did not become training pairs. The job-ad rule is still too broad, and this sample is where that showed up. The rule was not edited afterward.

## Accepted topics

Twenty-three topics were stored. Four of them are not usable:

| Row | Topic | Auditor judgment |
| --- | --- | --- |
| `holdout-x-short_observation-01` | growing faster than a larger competitor | The post says growing more slowly than a larger competitor means falling behind. The topic flips the comparison. |
| `holdout-x-original_argument-01` | hiring a strategist in startups | The post says a startup does not need a strategist. The topic drops the negation. |
| `holdout-x-authentic_question-01` | requiring VCs to be nominated by woman founders at SaaStrAnnual | The topic copies the proposal. It is the conclusion, not a subject. |
| `holdout-linkedin-original_argument-04` | maintaining ARR at Initial Scale | The post says to keep about half of ARR as cash. "Maintaining ARR" names a different claim. |

Fifteen other topics name the subject without the punch line. Examples that passed this read: "monitoring AI agents," "deciding whether to accept a strong M&A offer," "types of VC-backed startup board meetings," and "revenue growth rates at different revenue levels." Four more are faithful but weak for this adapter: a Game of Thrones aside, a Mayfair joke, an iPad crack, and "launching a new idea."

On the pre-registered rule, 4 unsafe accepts out of 23 is a fail. A 95% interval is not computed: the sample is small, two families are repeated, and the cells were filled by class rather than by the corpus rate. The point estimate of unsafe accepts is 4/23.

## Abstentions

Three topic-eligible X posts produced no accepted topic:

- "asking_for_money" was a one-token topic and was rejected by the three-word floor. The post is a real observation about asking for money directly.
- "Silos-in-the-Enterprise" was also one token and misses the point of the seat-count post. Rejecting that topic was right.
- "investor phases" is a fair two-word topic for a long post about investors being hungry or full. The three-word floor rejected it. That floor was set on the regression set. It is not changed here.

## Decision

Bulk labeling is not ready. The classifier now keeps event schedules, signup posts, and link pointers away from the model, which is the failure v3 had on `fresh-linkedin-021`. The topics that do get through still include stance errors and one copied proposal. High acceptance is not the goal, and these accepts are not clean enough to write a training file.
