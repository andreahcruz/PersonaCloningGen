# Error taxonomy

A row gets one automated decision. None of these decisions is a human approval.

| Decision | When it is used |
| --- | --- |
| `AUTO_ACCEPT` | The topic names the post's subject, the deterministic checks are clear, and the verifier accepts it. |
| `AUTO_REJECT` | The post is a promotion, job ad, event listing, link pointer, third-party quotation, or has too little context to label. These are not rewritten. |
| `ABSTAIN_UNCERTAIN` | A topic error was repairable, and two repair attempts still did not produce an accepted topic. |

## Repairable topic failures

`negation_reversal`, `comparison_reversal`, `causal_reversal`, `stance_stronger_than_post`, `unsupported_fact`, `wrong_measure`, `answer_leak`, `excessive_copying`, `too_vague`, `not_a_user_topic`, `uncertain`.

The generator sees the post, the previous topic, and these codes. It may revise the topic twice. Each revision is checked from scratch. A repeated or empty revision does not count as progress. The acceptance rule does not loosen on the second try.

## Nonrepairable content failures

`advertisement`, `event_listing`, `job_listing`, `link_pointer`, `third_party_quotation`, `insufficient_context`, `content_type_mismatch`, `repost_or_quote`.

`content-class-v1.1` supplies the class. Extra deterministic patterns catch a rocketship hiring pitch, a named summit lineup, a "my answer to" link, a short clip or podcast pointer, and a post that is mostly a quotation. Those patterns are in `config/deterministic.py`. They are not exceptions for particular ids.

## What is stored

Each attempt records the topic, the reason codes, the verifier note, the model, and the elapsed time. `style_suitable` stays true for an authentic post whose topic was abstained. It is false when the content itself is rejected. `topic_suitable` is true only for `AUTO_ACCEPT`. The original post is not rewritten, and a rejected topic is not replaced with a generic instruction.

## Verifier

Generation and repair use `qwen2.5:32b`. Verification uses the frozen `topic-verify-v1` prompt on local `qwen2.5:14b`, so the checker is not the same model that wrote the topic. The two models can still share failure modes. A 14B accept is not human ground truth, and it is not a precision estimate for topics that have no audit label.
