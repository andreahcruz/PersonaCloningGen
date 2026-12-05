# Development results

The prefixed base-model LoRA finished 103 steps and was applied to the pinned instruct snapshot. It does not advance. The no-prefix transfer from `EXP-20261116-001`, scored on the same 24 titles, also does not advance. Confirmation topics were not generated. Checkpoint 250 stays the selected adapter.

Lower style and perspective distances are closer to the October blog reference. Differences are candidate minus the left arm. Intervals are paired, seed 298.

## Means, 24 development titles

| Arm | Full style | First 200 words | Perspective | Topic coverage | Words | Sentence-final | Citation artifacts | Source 8-grams |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Checkpoint 250 | 0.622 | 0.655 | 0.452 | 0.811 | 714 | 0.500 | 0.167 | 0.208 |
| Prefix transfer | 1.884 | 1.697 | 0.861 | 0.888 | 453 | 0.750 | 0.000 | 0.167 |
| No-prefix transfer | 1.936 | 2.004 | 0.832 | 0.763 | 455 | 0.750 | 0.083 | 0.000 |

Checkpoint 250 stopped on eos for 21 titles and on length for 3. Both transfers stopped on eos for all 24.

## Prefix minus checkpoint 250

| Check | Mean difference | Interval | Rule |
|---|---:|---|---|
| Full style | +1.262 | [+1.127, +1.397] | Fails. The interval is above zero. |
| Perspective | +0.409 | [+0.298, +0.520] | Fails. Worse by more than 0.05. |
| First 200 words | +1.042 | [+0.893, +1.192] | Fails. The interval lies entirely above +0.05. |
| Topic coverage | +0.077 | [+0.004, +0.152] | Passes. |
| Citation rate | −0.167 | [−0.333, −0.042] | Passes. |
| Sentence-final rate | +0.250 | [−0.042, +0.542] | Passes. |
| Source 8-gram count | −0.042 | [−0.375, +0.250] | Passes. |
| Words | −261 | [−432, −102] | Reported separately. |

## No-prefix minus checkpoint 250

Full style +1.314 [+1.130, +1.501]. Perspective +0.380 [+0.245, +0.528]. First 200 words +1.349 [+1.166, +1.547]. Topic coverage −0.048 [−0.140, +0.045]. Words −259 [−424, −105]. The same three style checks fail.

## Prefix minus no-prefix

This contrast isolates the style identifier at the same training budget. Full style −0.052 [−0.247, +0.129]. First 200 words −0.307 [−0.525, −0.088]. Perspective +0.029 [−0.119, +0.176]. Topic coverage +0.125 [+0.070, +0.184]. Words −2 [−32, +30]. The identifier moved the opening and the title-word coverage relative to the no-prefix adapter. It did not produce a full-draft style gain whose interval excludes zero, and both adapters remain far from checkpoint 250.

## One development row

`development:00` is the first frozen title, “The 1 Simple Test to Know if You’ve Actually Hired a Real VP of Product or Customer Success.” Checkpoint 250 stays on that hiring test in the first person. The prefix draft repeats the title as a heading and turns it into generic founder advice. The no-prefix draft replaces the title with a different claim about what separates good VPs from great ones. This is one row, not a separate score.

Writing-quality judging was not run.
