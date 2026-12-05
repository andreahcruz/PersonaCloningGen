# Development confirmation versus the independent X panel

The prompts were not edited for this comparison, and the comparison is not a reason to train.

## Recorded results for step 735 on X

| Panel | Direct | Joint success | Finished | Inside 280 characters | Source |
| --- | --- | --- | --- | --- | --- |
| Development confirmation | 4/10 | 4/10 | 10/10 | 10/10 | DEC-047 and EXP-20261202-005 `RESULTS.md`, Panel A |
| Independent panel | 25/30 | 23/30 | 26/30 | 30/30 | EXP-20261203-001 arms C, saved topic reading |

LinkedIn on the same development confirmation was direct on 8/10 and jointly successful on 6/10. Independent LinkedIn for step 735 is direct on 23/30 and jointly successful on 17/30. Those LinkedIn rates move less than the X rates. The X jump is the one that needs an explanation.

## What the requests actually ask

The independent X prompts name a taxonomy label and nothing else. The form is “Write an X post in the style of Jason Lemkin about: {label}.” Labels include startup hiring, AI adoption, startup fundraising, and startup competition. The longest independent prompt is 217 characters. No source body and no specific angle is in the prompt. “Startup competition” is the taxonomy name for market competition; several base drafts read it as a pitch contest and were coded partial.

The development confirmation asked for particular angles. The recorded misses include a hiring draft that stayed on a title, a large-buyer draft about buying a startup, and a product-market-fit draft that stayed an installation anecdote. Those are harder requests than “write about startup hiring.”

Topic mix also differs. The independent X panel is dominated by a few broad labels repeated across 30 test-split rows. The confirmation set was built to probe the failure modes found in development. A set designed around known misses will show a lower direct rate even if the model has not changed.

## What this does and does not show

The independent panel measures a more source-compatible population: short prompts whose requested content is a label the model has seen as a topic, rather than a specific question about that topic. The higher independent direct rate, 25/30 against 4/10, is consistent with that easier demand. It is not, by itself, evidence that step 735 generalized to harder application questions.

Completion and length tell a different story. Development X was already 10/10 finished and inside 280 characters. Independent X is 26/30 finished and 30/30 inside the limit. The length behavior held. Four independent drafts named the topic or a nearby topic and still failed the completion rule.

The two panels stay separate in every table. Development model selection, including the rejected step 86 update, is not independent evidence.
