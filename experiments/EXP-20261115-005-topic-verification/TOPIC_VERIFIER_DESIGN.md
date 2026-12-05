# Topic verifier

The generator remains `social-label-v4` from EXP-20261115-004. The classifier in this directory is `content-class-v1.1`. The new stage is `topic-verify-v1` in `config/verify_topic.py`. It sees the original post and the proposed topic. It does not see the generator's rationale, and it does not rewrite either text.

The same local model, `qwen2.5:32b` at temperature 0, may run both stages. Agreement between them is not ground truth. The audit in `FRESH_LABEL_VALIDATION.md` is the check that matters.

## Decisions

| Decision | Meaning |
| --- | --- |
| `ACCEPT` | The topic is supported, the polarity matches, and it does not state the punch line. |
| `REJECT` | Reversal, wrong measure, invented claim, copied answer, or the post is an ad, listing, job notice, or link pointer. |
| `NEEDS_HUMAN_REVIEW` | The model cannot confirm the polarity, or the topic is too vague to judge. |

Only `ACCEPT` can become a training instruction. Review and reject do not fall back to a generic topic. A neutral subject is allowed. No angle is stored.

Reason codes include `negation_reversal`, `comparison_reversal`, `causal_reversal`, `unsupported_fact`, `answer_leak`, `stance_stronger_than_post`, `advertisement`, `event_listing`, `job_listing`, and `link_pointer`. If the model says `ACCEPT` and also emits a blocking code, the record is stored as `REJECT`.

## What was changed once, on the development pairs

The first prompt rejected the comparison reversal and the dropped negation. It still accepted the cash-versus-ARR topic and the copied nomination proposal. One prompt edit added those two failure modes in general language. The prompt was not edited again. The fresh sample was drawn after that freeze.

The development cost of that edit is recorded in `VERIFIER_REGRESSION_RESULTS.md`: a previously fair growth-rate topic was rejected, and two fair topics were sent to review.
