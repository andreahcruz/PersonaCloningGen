# Paired results

Diagnostic only. Differences are the right arm minus the left arm. Intervals use the existing paired summary with seed 298. Lower style and perspective distances are closer to the October blog reference. No adapter is selected from this file.

The title-prompt rows are copied from `EXP-20261122-008`. The other rows are new. Checkpoint 250 and both adapters were unchanged after generation.

## Means

| Arm | Full style | First 200 words | Perspective | Topic | Words | Sentence-final | Stops |
|---|---:|---:|---:|---:|---:|---:|---|
| Checkpoint, title prompt | 0.622 | 0.655 | 0.452 | 0.811 | 714 | 0.500 | 21 eos, 3 length |
| Checkpoint, identifier instruction | 0.631 | 0.719 | 0.487 | 0.856 | 803 | 0.708 | 21 eos, 3 length |
| Identifier adapter, title prompt | 1.884 | 1.697 | 0.861 | 0.888 | 453 | 0.750 | 24 eos |
| Identifier adapter, identifier instruction | 1.914 | 1.771 | 0.872 | 0.831 | 447 | 0.792 | 24 eos |
| Identifier adapter, prefix continuation | 1.331 | 1.240 | 0.614 | 0.800 | 561 | 0.625 | 18 eos, 6 length |
| No-prefix adapter, title prompt | 1.936 | 2.004 | 0.832 | 0.763 | 455 | 0.750 | 24 eos |
| No-prefix adapter, identifier instruction | 1.920 | 1.958 | 0.915 | 0.725 | 444 | 1.000 | 24 eos |

The continuation first-200 mean uses 23 drafts. One continuation was shorter than 200 words.

## Identifier instruction minus title prompt, same identifier adapter

| Measure | Mean | Interval |
|---|---:|---|
| Full style | +0.030 | [−0.200, +0.267] |
| First 200 words | +0.074 | [−0.092, +0.244] |
| Perspective | +0.012 | [−0.155, +0.188] |
| Topic coverage | −0.057 | [−0.105, −0.012] |
| Words | −5 | [−45, +34] |
| Sentence-final rate | +0.042 | [−0.208, +0.292] |

## Prefix continuation minus title prompt, same identifier adapter

| Measure | Mean | Interval |
|---|---:|---|
| Full style | −0.553 | [−0.738, −0.376] |
| First 200 words | −0.437 | [−0.667, −0.217] |
| Perspective | −0.247 | [−0.387, −0.104] |
| Topic coverage | −0.088 | [−0.154, −0.022] |
| Words | +109 | [+3, +227] |

## Prefix continuation minus checkpoint 250 under the identifier instruction

Full style +0.700 [+0.549, +0.840]. First 200 words +0.522 [+0.330, +0.713]. Perspective +0.127 [−0.005, +0.259]. Topic coverage −0.057 [−0.139, +0.022]. Words −242 [−431, −40].

## Same identifier instruction across models

Identifier adapter minus no-prefix adapter: full style −0.005 [−0.182, +0.188]. First 200 words −0.188 [−0.343, −0.031]. Perspective −0.042 [−0.208, +0.125]. Topic coverage +0.105 [+0.040, +0.178].

Identifier adapter minus checkpoint 250: full style +1.283 [+1.091, +1.505]. Perspective +0.386 [+0.227, +0.544]. Words −356 [−526, −188].

No-prefix adapter minus checkpoint 250: full style +1.288 [+1.117, +1.463].

## Prompt change on the controls

Checkpoint identifier instruction minus checkpoint title prompt: full style +0.009 [−0.098, +0.109]. Topic coverage +0.045 [+0.009, +0.086].

No-prefix identifier instruction minus no-prefix title prompt: full style −0.016 [−0.251, +0.230].
