# Selected checkpoint

The selection rule was frozen in `TRAINING_PLAN.md` before training. A new checkpoint had to improve style or perspective by at least 0.05 on the 32 validation prompts, avoid a regression larger than 0.05 on the other metric, keep the improved metric's interval from indicating a regression above 0.02, and avoid a copy-rate or citation-rate rise above 0.10 or a sentence-final drop above 0.15. If several passed, the earliest checkpoint within 0.02 of the best combined score would be chosen.

No snapshot passed.

| Step | SHA-256 | Eligible |
| --- | --- | --- |
| 50 | `23eae4063ff95f81fab371e6146399ca238d7011af17c1c399e7a3fca5dea849` | no |
| 100 | `40e0c2f435e24ce34017a2feb98267d07fd83a0255f9e7b4524e9dfa1503dac2` | no |
| 150 | `0dfc08f134cda434bb3d2e039b3e69feefaa22eedec1bb885dd8145c3354b8e2` | no |
| 200 | `adb25c2c2f8f819137c125596b90268dcfc5609a1a6616d042f36a1a16fdb8a9` | no |
| 215 | `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702` | no |

Step 215 is closest, with a combined difference of −0.016. That is below the 0.05 improvement required on either primary metric, and both intervals include zero. Dear SaaStr source copying is higher at step 215. The retained adapter remains checkpoint 250, `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The new adapter is not promoted.
