# Final metric results

Sixty-four drafts were scored. Differences are checkpoint 250 minus the base model. A negative style or perspective difference means checkpoint 250 is closer to the validation reference. Profiles follow `score_suite.py` for the test split: 178 Dear SaaStr validation posts and 499 conventional validation posts. The development panels that dropped the frozen validation prompt ids used 162 and 483. Those counts are not this table.

`local_coherence` is adjacent-sentence content-word overlap. It is not a judgment of logical consistency. Fixed-length style is omitted when a draft has fewer than that many words, so those paired counts are below 32. No measure was combined into one score.

## Absolute means

| Stratum | Arm | Drafts | EOS | Cap | Sentence-final | Mean tokens | Style | 200-word style | 400-word style | Perspective | Topic | Repetition | Lexical overlap | Citation drafts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dear SaaStr | Base | 16 | 16 | 0 | 5 | 583 | 2.156 | 1.822 (16) | 1.541 (12) | 0.725 | 0.921 | 0.0001 | 0.0086 | 1 |
| Dear SaaStr | Checkpoint 250 | 16 | 15 | 1 | 8 | 594 | 0.851 | 0.893 (13) | 0.721 (7) | 0.612 | 0.881 | 0.0000 | 0.0194 | 3 |
| Conventional | Base | 16 | 16 | 0 | 11 | 616 | 1.560 | 1.494 (16) | 1.191 (13) | 0.866 | 0.885 | 0.0001 | 0.0111 | 0 |
| Conventional | Checkpoint 250 | 16 | 16 | 0 | 10 | 818 | 0.669 | 0.773 (14) | 0.669 (10) | 0.668 | 0.805 | 0.0003 | 0.0145 | 3 |
| Pooled | Base | 32 | 32 | 0 | 16 | 600 | 1.858 | 1.658 (32) | 1.359 (25) | 0.796 | 0.903 | 0.0001 | 0.0098 | 1 |
| Pooled | Checkpoint 250 | 32 | 31 | 1 | 18 | 706 | 0.760 | 0.831 (27) | 0.690 (17) | 0.640 | 0.843 | 0.0002 | 0.0169 | 6 |

The parenthetical counts are the drafts long enough for that fixed span. Citation drafts are the existing `score_suite.py` artifact check. Checkpoint 250 had 3 `pic.twitter.com` hits and 6 URL hits. The base model had 1 URL hit and no `t.co` or `pic.twitter.com` hit. Neither arm had a `t.co` hit.
