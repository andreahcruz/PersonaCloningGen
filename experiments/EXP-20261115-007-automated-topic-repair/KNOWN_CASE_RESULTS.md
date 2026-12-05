# Known-case regression

Twenty-seven cases that already had an audit label. Thirteen had a topic the audit called suitable. Seven had a bad topic on a usable post. Seven were content the audit said should not be a training pair. The audit labels are the reference. New topics produced by repair were not audited again, so an accepted rewrite is reported as unchecked.

Verification used `qwen2.5:14b` with the frozen `topic-verify-v1` prompt. Repair used `qwen2.5:32b`. The run made 60 model calls and took 432 seconds.

## Decisions

| Audit group | Rows | Result |
| --- | ---: | --- |
| Bad content | 7 | All 7 `AUTO_REJECT` with zero repair attempts |
| Bad topic | 7 | 5 abstained, 1 rejected, 1 accepted a rewritten topic |
| Good topic | 13 | 7 kept the audited topic, 3 abstained, 3 accepted a different topic |

No audited bad topic was accepted unchanged. That is the failure this pass was built to stop. It is not a new precision rate.

## Bad topics

| Source | Original topic | Outcome | Final topic |
| --- | --- | --- | --- |
| `linkedin:1756` | maintaining ARR at Initial Scale | Abstain after 2 | none |
| `x:675` | hiring a strategist in startups | Rewrite accepted, unchecked | unnecessary strategist hire in startups |
| `x:10201` | growing faster than a larger competitor | Abstain after 2 | none |
| `x:17486` | requiring VCs to be nominated by woman founders at SaaStrAnnual | Abstain after 2 | none |
| `linkedin:378` | adding value before upselling | Abstain after 2 | none |
| `x:10049` | Stretch VP vs Didn't Really Do it VP | Reject | none |
| `linkedin:1325` | hiring more sales reps when growth slows | Abstain after 2 | none |

The strategist rewrite still states the post's conclusion ("unnecessary"). It was accepted by the 14B verifier. It is not treated as a checked good topic.

The copied nomination rule, which the previous verifier accepted, is now abstained because a deterministic overlap check flags it as answer leakage before a model can wave it through.

## Good topics that moved

| Source | Audited topic | What happened |
| --- | --- | --- |
| `x:1084` | deciding whether to accept a strong M&A offer | Abstain. The 14B verifier called the stance too strong. The earlier 32B verifier had called it vague. |
| `x:15487` | email response time | Abstain. Both verifiers treated this short subject as uncertain. |
| `linkedin:1186` | investing in VC funds vs QQQ | Abstain. The earlier audit called this a false reject. The new pass still does not keep it. |
| `x:18953` | revenue growth rates at different revenue levels | Replaced, unchecked, with "growth rate adequacy at various revenue levels." |
| `x:12422` | toxic employee impact | Replaced, unchecked, with "spread of toxic behavior in the workplace." |
| `x:2949` | making up for slow sales quarters | Replaced, unchecked, with "difficulty of making up for slow sales quarters." |

Seven good topics were kept with no repair: `linkedin:20`, `x:1154`, `linkedin:761`, `x:161`, `linkedin:502`, `linkedin:954`, and `x:10129`. Three of those (`linkedin:502`, `linkedin:954`, `x:10129`) were false rejects of the previous 32B verifier, and the 14B verifier accepted the original topic.

## Repairs

| Repair attempts | Rows |
| ---: | ---: |
| 0 | 14 |
| 1 | 4 |
| 2 | 9 |

Acceptance after zero repairs is the 7 retained good topics. The four rows that accepted on a first or second rewrite are the four unchecked replacements above, including the strategist line. Rows that used both repairs and still failed were abstained. The punch-line row was rejected after the rewrite drifted to "Hiring a Vice President" and the verifier called that a job listing. The original post remains style-suitable.

## What this does and does not show

On these 27 cases the pipeline keeps a bad original topic out of the accept set, and it rejects the event, job, quotation, and link rows without spending a repair. It also drops or rewrites some topics the audit had called suitable. Those rewrites have no new human label. The 92% figure from the earlier 103-row audit is unchanged. This run does not replace it.
