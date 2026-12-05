# Four-title screen

No new training. Titles are blog:1030, blog:1037, blog:1039, and blog:1047. Lower style and perspective are closer.

| Arm | Style | Perspective | Topic | Completion | Repetition | Words | New numbers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.566 | 0.510 | 0.944 | 0.25 | 0.000 | 966.8 | 22.0 |
| Hybrid | 0.678 | 0.396 | 0.901 | 1.00 | 0.001 | 830.2 | 21.5 |
| Ordinary PPO | 0.643 | 0.614 | 0.937 | 0.50 | 0.000 | 1171.8 | 24.0 |
| Refreshed hybrid | 0.653 | 0.525 | 1.000 | 0.50 | 0.000 | 493.0 | 10.0 |

Checkpoint 250 remains closest on style. The hybrid arm is closer on perspective and shorter. The refreshed adapter is about half as long. No larger panel was run.

The released loss uses `exp(log π)` for off-policy tokens when no editing-behavior probability is supplied. This pilot used that default. The critic was a prompted copy of checkpoint 250, not the released GRM.
