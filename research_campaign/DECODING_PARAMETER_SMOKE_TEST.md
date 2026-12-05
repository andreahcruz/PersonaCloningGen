# Decoding parameter smoke test

Three development requests, one per medium: X on development:00, LinkedIn on development:04, and the Dear SaaStr blog on development:06. Social requests use the topic-conditioned instruction, which is an experimental deviation from the single historical placeholder prompt. The blog request uses the historical instruction.

Retain A unless a config improves medium style by at least 0.05 on two mediums, without raising repetition by more than 0.01, adding an incomplete ending, or dropping topic coverage by more than 0.05. One sample per cell cannot override this margin.

| Config | Medium | Style | Topic | Repetition | Incomplete |
|---|---|---:|---:|---:|---:|
| A | x | 0.455 | 0.444 | 0.0 | 0 |
| A | linkedin | 0.424 | 0.556 | 0.0 | 1 |
| A | blog | 0.68 | 1.0 | 0.0 | 0 |
| B | x | 0.423 | 0.667 | 0.0 | 0 |
| B | linkedin | 0.465 | 0.889 | 0.0 | 1 |
| B | blog | 0.593 | 1.0 | 0.0008 | 0 |
| C | x | 0.348 | 0.556 | 0.0 | 1 |
| C | linkedin | 0.519 | 0.556 | 0.0 | 0 |
| C | blog | 0.389 | 1.0 | 0.0 | 1 |
| D | x | 0.367 | 0.444 | 0.0 | 1 |
| D | linkedin | 0.598 | 0.556 | 0.0 | 0 |
| D | blog | 0.932 | 1.0 | 0.0 | 0 |
| E | x | 0.395 | 0.333 | 0.0 | 0 |
| E | linkedin | 0.461 | 0.556 | 0.0 | 0 |
| E | blog | 0.84 | 1.0 | 0.0 | 0 |
| F | x | 0.333 | 0.222 | 0.0 | 0 |
| F | linkedin | 0.43 | 0.556 | 0.0 | 0 |
| F | blog | 0.677 | 1.0 | 0.0 | 0 |

Qualifying configs: none. Adopted decoding: A. A single qualifying config was not identified.

The earlier closeout comparison changed temperature to 0.5 and 0.9 and the repetition penalty to 1.05 and 1.00. Those runs are not this grid. They already showed that removing the repetition penalty caused loops, and a 0.9 temperature movement was smaller than seed noise. This smoke test does not replace that record.

Every X sample hit the 256-token ceiling, so those style numbers are distances on unfinished posts. LinkedIn A and B also hit 768 tokens and were high-confidence incomplete. Blog C improved style by more than 0.05 and so did X C, which would have been two mediums, but both of those drafts were incomplete, so the rule blocked C. Blog D and E moved style the wrong way by a large amount. No config cleared the rule. Temperature 0.7, top-p 0.9, and repetition penalty 1.15 stay in place. Repetition stayed at or near zero across the grid.
