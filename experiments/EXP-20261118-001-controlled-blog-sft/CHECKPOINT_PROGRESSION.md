# Checkpoint progression

One trajectory, 215 optimizer steps, accumulation 16. Host RAM stopped the process after steps 82, 102, and 159. Each resume kept the optimizer, scheduler, and RNG state. Wall time for the four launches was 73.7 minutes. The mean of the 215 logged step losses is 2.171. The `train_loss` 0.5282 in `metrics/training.json` is only the last resume, steps 160–215.

| Steps | Mean logged loss |
| --- | ---: |
| 1–50 | 2.318 |
| 51–100 | 2.238 |
| 101–150 | 2.146 |
| 151–215 | 2.025 |

Loss declined. Held-out style and perspective did not follow that decline.

Pooled validation difference versus checkpoint 250 (candidate minus checkpoint 250; negative style or perspective is closer to the author):

| Checkpoint | Style | Perspective | Combined |
| --- | ---: | ---: | ---: |
| 50 | +0.082 [0.010, 0.160] | +0.057 [−0.051, 0.159] | +0.070 |
| 100 | +0.020 [−0.081, 0.135] | −0.009 [−0.117, 0.094] | +0.006 |
| 150 | −0.012 [−0.085, 0.062] | +0.051 [−0.080, 0.187] | +0.019 |
| 200 | +0.049 [−0.031, 0.135] | −0.044 [−0.147, 0.055] | +0.003 |
| 215 | −0.008 [−0.080, 0.073] | −0.024 [−0.115, 0.069] | −0.016 |

Step 50 is farther from the author on style. Later checkpoints sit near checkpoint 250. Step 215 is the closest combined score, and its intervals include zero on both primary metrics. Adapter SHA-256 values are in `SELECTED_CHECKPOINT.md`.
