# Confirmation results

Experiment `EXP-20261126-001-dpo-confirmation`. Seventy-two drafts, three arms by 24 confirmation titles. No draft was empty, and none was regenerated. Checkpoint 250 remains selected. This comparison does not promote the 12-pair DPO adapter.

The panel is the reassigned confirmation slice from `FROZEN_EVALUATION_TOPICS.jsonl`. It has 12 conventional titles and 12 Dear SaaStr titles. All 24 articles were training text for the separate all-blog adapter, which is not an arm. Twelve families have historical checkpoint 250 generations. This is the first score of the original 12-pair DPO adapter on these titles. The panel is now consumed for this comparison.

Identities checked before generation and again after scoring:

- Pinned base snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`
- Checkpoint 250 safetensors `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`
- 12-pair DPO directory `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`

Decoding stayed at temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2008 new tokens. Retrieval, persona, format, and LightRAG stayed off. The October train profile was not rebuilt.

Lower style and perspective distances are closer to that train profile. Differences are the first arm minus the second. Intervals are 95 percent paired bootstraps, seed 298. Six primary intervals were registered. There is no multiplicity adjustment. An interval that excludes zero is a finding for that metric. It is not an overall win. An interval that includes zero is unresolved.

## Primary intervals

DPO minus checkpoint 250:

| Metric | n | Mean difference | 95 percent interval | Reading |
| --- | ---: | ---: | --- | --- |
| Full-article style | 24 | −0.092 | [−0.137, −0.050] | Closer |
| First 200 words | 21 | −0.047 | [−0.102, +0.008] | Unresolved |
| Perspective | 24 | −0.021 | [−0.136, +0.103] | Unresolved |

Checkpoint 250 minus the base:

| Metric | n | Mean difference | 95 percent interval | Reading |
| --- | ---: | ---: | --- | --- |
| Full-article style | 24 | −1.199 | [−1.365, −1.035] | Closer |
| First 200 words | 22 | −0.990 | [−1.199, −0.788] | Closer |
| Perspective | 24 | −0.168 | [−0.308, −0.013] | Closer |

On the registered rule, DPO is closer than checkpoint 250 on full-article style only. The first-200-word and perspective contrasts are unresolved. Checkpoint 250 is closer than the base on all three primary metrics.

## Arm means

| Arm | Full style | First 200 | First 200 n | Perspective | Words | Sentence-final | Citations | New digits | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1.852 | 1.676 | 24 | 0.693 | 481 | 0.38 | 0.00 | 4.8 | 22.1 |
| Checkpoint 250 | 0.654 | 0.712 | 22 | 0.525 | 662 | 0.54 | 0.25 | 16.6 | 58.2 |
| DPO | 0.562 | 0.653 | 22 | 0.504 | 832 | 0.42 | 0.13 | 17.0 | 66.1 |

First-400-word means, where the draft has at least 400 words: base 1.401 (22 drafts), checkpoint 250 0.647 (13), DPO 0.587 (18).

Topic coverage means are 0.892, 0.865, and 0.865. Repetition is 0 for every arm. Mean source 8-gram overlap with the reference article is 0.083 for every arm.

## Secondary paired results, DPO minus checkpoint 250

| Metric | n | Mean difference | 95 percent interval |
| --- | ---: | ---: | --- |
| First 400 words | 10 | −0.046 | [−0.108, +0.014] |
| Topic coverage | 24 | 0.000 | [−0.051, +0.055] |
| Words | 24 | +170 | [−43, +379] |
| Repetition | 24 | 0 | [0, 0] |
| Source 8-grams | 24 | 0 | [0, 0] |
| New digits | 24 | +0.38 | [−6.7, +7.0] |
| Sentence-final | 24 | −0.125 | [−0.417, +0.167] |
| Citation artifact | 24 | −0.125 | [−0.292, +0.042] |

Every one of these intervals includes zero or is exactly zero. Grounding and numerical counts do not decide the comparison. DPO does not show a rise in source overlap. Citation artifacts are less common in the mean (0.13 versus 0.25), and that interval includes zero. New digits are similar for DPO and checkpoint 250. Both use more title-absent numbers than the base: checkpoint 250 minus base is +11.8, interval [+5.6, +18.8].

Three checkpoint 250 drafts and six DPO drafts hit the 2008-token cap. No base draft did. Those drafts stay in the table. Total generation time was 530 seconds for the base, 1,396 seconds for checkpoint 250, and 1,587 seconds for DPO.

Exact paired records are `PAIRED_COMPARISONS.json`. Subgroup tables are in `SUBGROUP_ANALYSIS.md`. The length check is in `LENGTH_CONFOUND_ANALYSIS.md`.
