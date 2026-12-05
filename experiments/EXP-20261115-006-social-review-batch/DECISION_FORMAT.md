# Human decision export

Decisions append to `human_decisions.jsonl`. A later line for the same `review_id` replaces the earlier one when the page reloads. The file is the record. `review_candidates.json` is not edited by a decision. Every candidate starts with `style_suitable`, `topic_suitable`, `final_human_verification`, `rejection_reason`, and `human_decision` unset. Classifier eligibility stays on `style_eligible` and `topic_eligible`.

Each line:

| Field | Meaning |
| --- | --- |
| `review_id` | Stable id, `review-linkedin-001` or `review-x-001` |
| `source_document_id` | Admitted document id, such as `linkedin:396` |
| `group_id` | Source family |
| `platform` | `linkedin` or `x` |
| `decision` | One of the six review choices |
| `explanation` | Optional note |
| `style_suitable` | True unless the decision is unsuitable content. Null if the row needs further review. |
| `topic_suitable` | True only for `accept_topic` |
| `final_human_verification` | `accepted`, `rejected`, or `needs_further_review` |
| `rejection_reason` | The decision name, or null when the topic is accepted |
| `saved_at` | UTC timestamp |

`accept_topic` is the only value that can enter a topic-conditioned training pair. The other five do not.
