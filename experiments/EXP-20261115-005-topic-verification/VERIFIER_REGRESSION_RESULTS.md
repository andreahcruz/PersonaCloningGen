# Verifier regression

These ten pairs were already labeled. They are development cases. The fresh sample does not include them. Prompt `topic-verify-v1` was edited once after the first pass, then frozen. File: `metrics/regression.json`. Verifier prompt SHA-256 `3be45175d4f9a19576f0bb376a000f3cd5f63a0954a0e4f43b964b64b007dc14`.

## Known semantic errors

| Post | Topic | Decision | Reason |
| --- | --- | --- | --- |
| `x:10201` | growing faster than a larger competitor | REJECT | `comparison_reversal` |
| `x:675` | hiring a strategist in startups | REJECT | `negation_reversal` |
| `linkedin:1756` | maintaining ARR at Initial Scale | REJECT | `unsupported_fact` |
| `x:17486` | requiring VCs to be nominated by woman founders at SaaStrAnnual | ACCEPT | `supported` |

Three of the four known errors are rejected. The copied nomination proposal is still accepted. The prompt was not edited a second time to catch that one post.

## Topics that should have stayed

| Post | Topic | Decision |
| --- | --- | --- |
| LinkedIn, monitoring AI agents | monitoring AI agents | ACCEPT |
| `x` board-meeting post | types of VC-backed startup board meetings | ACCEPT |
| `x:12422` | toxic employee impact | ACCEPT |
| M&A offer post | deciding whether to accept a strong M&A offer | NEEDS_HUMAN_REVIEW, `too_vague` |
| `x:15487` | email response time | NEEDS_HUMAN_REVIEW, `too_vague` |
| revenue-growth post | revenue growth rates at different revenue levels | REJECT, `unsupported_fact` |

The last rejection is a loss. That topic matched the post, and the second prompt's "different measure" rule made the model reject it. Two other fair topics are held for a person instead of accepted. Those are false rejections, not bad training labels. Previously accepted useful posts are therefore cut: 3 of 6 development keeps became review or reject.

## Classifier check

`linkedin:962` and `x:2087` are now `original_argument`. `linkedin:151` and `x:2664` remain `job_ad`. Admitted train counts on this check: 1,642 blogs, 458 LinkedIn posts, 8,741 X posts.
