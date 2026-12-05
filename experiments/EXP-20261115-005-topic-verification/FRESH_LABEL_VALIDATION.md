# Fresh label validation

The sample was drawn after the verifier prompt was frozen. Seed 501. 70 admitted-train LinkedIn posts and 70 admitted-train X posts, all topic-eligible under `content-class-v1.1`, excluding every source id from the earlier pilot, rerun, v3, and v4 files. Protocol: `config/validation_protocol.json`. The pipeline was not edited after `FRESH_VERIFIED.jsonl` was written. SHA-256 `3684db06a88c814a6b389352c3f3be34e051b0244727afa5b8096f42fc3d554b`.

The verifier is a filter. These judgments are the auditor's, not a second call to the same model.

## Yield

| Platform | Sampled | Generator topic | Verifier ACCEPT | REJECT | Review | No topic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LinkedIn | 70 | 69 | 61 | 7 | 1 | 1 |
| X | 70 | 58 | 42 | 7 | 9 | 12 |
| Total | 140 | 127 | 103 | 14 | 10 | 13 |

Acceptance yield is 103 of 140 sampled posts, 74%. LinkedIn 61/70. X 42/70. That is the count of labels the pipeline would train on, before this audit.

## Precision

A label counts as precise when the topic is supported, the stance and comparisons match, it does not state the recommendation, and the post is not an ad, event, job notice, quotation, or link pointer.

Eight of the 103 accepts failed that check:

| Row | Why it is not a training pair |
| --- | --- |
| `v5-linkedin-047` | SaaStr 2025 VIP summit announcement. Event listing. |
| `v5-linkedin-054` | RevenueCat "join a rocketship" post. Job advertisement. |
| `v5-linkedin-018` | A quoted claim plus a session link. |
| `v5-linkedin-021` | Topic "adding value before upselling" is the instruction in the post. |
| `v5-x-094` | "My Quora answer to ..." plus a link. |
| `v5-x-107` | A quoted news sentence, not an argument. |
| `v5-x-109` | A clip title plus names. Pointer. |
| `v5-x-099` | Topic repeats the punch line, "Stretch VP or Didn't Really Do it VP." |

95 of 103 accepts were suitable. Observed precision is 92%. LinkedIn 57/61 (93%). X 38/42 (90%). A normal approximation interval for 95/103 is about 85% to 96%. The interval includes 95%, so this sample does not prove the true rate is below the target. The observed rate is still below the 95% bar that was set before the run.

No accepted topic in this audit reversed a negation or a comparison. The serious errors are content type and copied answers. Zero stance reversals does not make the set ready.

This does not prove the remaining 95 labels are free of errors a later reader would catch.

## False rejections

Useful posts the verifier refused:

- `v5-linkedin-024`, "investing in VC funds vs QQQ." The post prefers the index fund. The topic names the comparison and does not reverse it.
- `v5-linkedin-049`, "AI SDRs vs Human SDRs." The post says the AI is better. The topic does not say the human is better.
- `v5-linkedin-067`, "risks of buying SaaS products owned by Private Equity." The post says not to buy one unless you have to. The topic is the risk, not a stronger claim.
- `v5-x-111`, "impact of having a VP of Demand Gen." The post asks whether more leads would help. The topic matches.
- `v5-x-137`, "making up for slow sales quarters." The same subject was accepted on the LinkedIn copy of this post. The topic does not say the fourth quarter saves the year.

Several `NEEDS_HUMAN_REVIEW` rows are also usable, including the 90-day contract-out post and "customer retention after vendor switch." Those are held, not trained. The verifier also correctly rejected a podcast link, a Paris event link, and "hire more reps when growth slows," which drops the post's "no."

## Decision

The pipeline is not ready for bulk labeling. It rejects the three development reversals it was shown, and it still accepts events, job pitches, link titles, and at least one copied recommendation on a new sample. The next social labels that go into a training file need a person looking at the accept queue. See `HUMAN_VERIFICATION_FALLBACK.md`.
