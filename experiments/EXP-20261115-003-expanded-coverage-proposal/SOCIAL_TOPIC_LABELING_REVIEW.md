# Social topic labeling review

Prompt version `social-label-v3` lives in `config/label_social_v3.py`. It does not edit author text. It does not label validation or test rows. Angles are stripped, so the stored instruction is topic-only. The prior v1 and v2 files in EXP-20261114-005 were not overwritten.

The prompt was fixed from the already published errors, then run once. It was not edited again after the fresh sample.

## Regression set, same known posts

File: `REGRESSION_LABELS.jsonl`, SHA-256 `336bd127124846db009e1e7e835e1cb87ecdf4b062f9b64e530863324000a647`. Model `qwen2.5:32b`, temperature 0.

| Post | v3 result |
| --- | --- |
| x-010, the compounding toxic-employee post | Still abstains. Style flag stays true. No topic. |
| x-050 | Topic accepted: delayed email responses. |
| x-075 | Topic accepted: Mailchimp's scale and success. |
| x-080 | Still abstains. |
| x-091 | Topic accepted: Easy Tech. That topic is too thin to train on. |
| fresh-x-015 | Still abstains. |
| linkedin-017 | Angle removed. Topic is "Founder roles in early-stage startups." The reversed "delegate the commercial roles" angle is gone. The topic also drops the keep-versus-delegate distinction, so it is not a repaired instruction. |
| linkedin-025 | Still accepted, topic "working at RevenueCat," with promotional content in the risks. |
| linkedin-061 | Still accepted. The risks name promotional content. |

## Fresh sample

`FRESH_V3_LABELS.jsonl`, SHA-256 `85f8076a04a775e83def81266e38c20149fbe33a98a1247c2c4d1818fa9b8ff2`. Fifty X and fifty LinkedIn admitted train posts. Seed 301. Every source id from the v1 pilot, the v2 rerun, and the prior fresh sample was excluded. No evaluation-owned row was labeled.

| Format | Labeled | Abstained |
| --- | ---: | ---: |
| X | 38 | 12 |
| LinkedIn | 43 | 7 |

Zero angles were stored. The mechanical gate abstained on one link-only post and one promotion. The model abstained on several other promotions by itself. It also labeled `fresh-linkedin-021` as "SaaStr Annual event schedule and activities." An event schedule received a topic. That is the failure this revision was supposed to close, and it appeared on the fresh sample rather than on a post used to write the prompt.

## What is safe to carry forward

Topic-only instructions are the right contract. The reversed angle on linkedin-017 cannot recur while angles are discarded. Style acceptance is recorded separately, so a missing topic does not delete the author text from a later style pool.

What is not safe is a bulk labeling pass or a social training file built from v3 topics. Promotions and schedules are still accepted. Some meaningful short X posts are still abstained. A vague topic can still pass. The next labeler change has to be tested on another fresh sample before any of the 8,047 unused X posts or 158 unused LinkedIn posts are written into a training instruction.
