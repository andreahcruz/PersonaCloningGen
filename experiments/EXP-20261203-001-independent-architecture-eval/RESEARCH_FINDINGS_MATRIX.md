# Research findings

Status labels: development, independent, exploratory, unsupported.

| Question | Status | Claim that is currently supported |
| --- | --- | --- |
| Which adapter writes blogs | development | Pass 2 remains the long-form adapter under DEC-046. |
| Which adapter writes X and LinkedIn | development | Step 735 remains the social adapter. The 114-pair update was rejected. |
| Does step 735 follow the requested X topic | independent, agent-assisted reading | On the reserved X prompts, step 735 was direct on 25/30 and jointly successful on 23/30. Pass 2 was jointly successful on 7/30. The base model was jointly successful on 0/30. |
| Base model, no context, independent arm A | independent, mechanical | X finished 0/30 and inside 280 characters 0/30, all `over_platform_limit`. LinkedIn finished 3/30, all 30 inside 3,000 characters, mostly `short_unpunctuated`. Blogs finished 17/30. All-draft blog style distance 2.016. An agent-assisted reading of the X drafts coded 28/30 direct and 2/30 partial. Joint X success is 0/30 because none cleared completion and the character cap. |
| Does persona prompting replace fine-tuning | independent, in progress | Arm F is registered and not yet scored as a finding. |
| Does the full pipeline justify its complexity | development | On the small December screen, the full stack did not beat fine-tuning only. The independent arm L is the check. |
| Are M1–M5 the same as later M0–M6 | unsupported | The labels are not treated as equivalent. |

Independent joint success is intentionally blank until the topic reading is recorded.
