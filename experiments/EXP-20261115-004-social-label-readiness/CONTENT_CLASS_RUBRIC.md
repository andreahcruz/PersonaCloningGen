# Style and topic rubric

Classifier version `content-class-v1` is `config/classify_content.py`, SHA-256 `ef9f4b5b2345ad0c6aa6af07d1d539eda963200122eccbe25135f898f747246a`. It reads the post text and the existing authorship and repost fields. It does not call a model and does not use the old 12-word or 50-word floors as a quality score.

`style_eligible` and `topic_eligible` are stored separately. In this version they are true for the same four classes, because those classes are the ones where the author text can supervise style and can also support a topic. A later abstention can leave style eligibility true while `topic_accept` is false. An advertisement can be classified correctly and still have both flags false.

| Class | Style | Topic | What it catches |
| --- | --- | --- | --- |
| `original_argument` | yes | yes | A finished claim or explanation of at least 45 words that is not an ad, listing, or pointer. |
| `short_observation` | yes | yes | A shorter original observation. Length does not reject it. |
| `authentic_question` | yes | yes | A question under 80 words with no URL. Longer posts that end in a question stay arguments. |
| `personal_anecdote` | yes | yes | A first-person past episode: yesterday, the other day, last week, "I just," "started to." |
| `link_pointer` | no | no | A URL with little text of its own, or "my answer to," "answer by," or "via @." |
| `promotion` | no | no | An attendance pitch or a signup, webinar, or "sign up" link. |
| `job_ad` | no | no | Hiring language, or "Join {Company}" next to hiring or employee language. |
| `event_schedule` | no | no | A day guide, two or more clock times plus event wording, "reasons to come," or five or more C-level titles in a post under 160 words. |
| `repost_or_quote` | no | no | The source repost flag, or a body that starts with `RT @`. |
| `ambiguous` | no | no | A quotation with no author commentary, fewer than six content words, or authorship that is not the target author. |

No admitted train social row hit `repost_or_quote`. Quoted lines without commentary are `ambiguous` / `third_party_quotation`: 434 X posts.

## Admitted train counts

From `metrics/class_counts.json`. All 9,199 rows are admitted train.

| Class | LinkedIn | X | Supervised tokens |
| --- | ---: | ---: | ---: |
| original_argument | 395 | 920 | 202,678 |
| short_observation | 0 | 6,148 | 218,796 |
| authentic_question | 4 | 254 | 7,622 |
| personal_anecdote | 28 | 57 | 15,913 |
| link_pointer | 0 | 732 | 27,737 |
| promotion | 8 | 113 | 10,628 |
| job_ad | 7 | 18 | 2,704 |
| event_schedule | 16 | 65 | 13,569 |
| ambiguous | 0 | 434 | 14,733 |

Topic-eligible rows: 427 LinkedIn and 7,379 X, together 7,806 posts and 445,009 supervised tokens. That token sum is the ceiling if every eligible post received a topic. It is not an accepted-label count. The 6,148 short X posts are 218,796 of those tokens. A future training file should not assume that using all of them is better for author fidelity.
