# Four-model comparison

Development panel, 24 titles, exploratory. Lower style and perspective distances are closer to the October reference. Paired intervals are 95 percent, seed 298. The difference is the first arm minus the second. No adapter is promoted. Checkpoint 250 stays selected.

The fresh LoRA and checkpoint 250 are not the same parameterization. Direct DPO starts from zeros on unmodified Llama and takes 24 steps at 5e-6. Checkpoint 250 is already a trained author adapter, and the optimized DPO arm continues from it for the same 24 steps and the same 12 pairs. This is a comparison of pipelines. It is not an equal-data comparison of SFT and DPO.

## Means

| Pipeline | Full style | First 200 | First 400 | Perspective | Topic | Words | Sentence-final | Cap | Citations | Source 8-grams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Unmodified Llama | 1.810 | 1.703 | 1.335 | 0.722 | 0.832 | 465 | 13/24 | 0/24 | 0.042 | 0.083 |
| B. Checkpoint 250 | 0.659 | 0.687 | 0.595 | 0.549 | 0.839 | 860 | 13/24 | 6/24 | 0.125 | 0.208 |
| C. Direct DPO step 12 | 1.882 | 1.741 | 1.384 | 0.643 | 0.848 | 461 | 11/24 | 0/24 | 0.125 | 0.000 |
| C. Direct DPO step 24 | 1.726 | 1.597 | 1.354 | 0.641 | 0.858 | 450 | 9/24 | 0/24 | 0.208 | 0.000 |
| D. Checkpoint 250 then optimized DPO, step 24 | 0.579 | 0.687 | 0.601 | 0.445 | 0.812 | 1,038 | 8/24 | 8/24 | 0.292 | 0.083 |
| Original DPO, historical | 0.592 | 0.678 | 0.585 | 0.407 | 0.820 | 935 | 10/24 | 7/24 | 0.083 | 0.083 |

## Direct DPO against its own start

Step 24 minus unmodified Llama: full style −0.083 (interval −0.221 to +0.052), first-200 style −0.106 (−0.235 to +0.018), perspective −0.081 (−0.189 to +0.024). All three intervals include zero. Word count is −15 words (−51 to +20). Sentence-final completion falls from 13 of 24 to 9 of 24, difference −0.167 (−0.375 to +0.042). Citation artifacts rise by 0.167 (interval +0.042 to +0.333), the one direct-versus-base interval that excludes zero, and it is a deterioration. Step 12 is farther from the reference than the base model on full style (+0.072, interval includes zero).

Twenty-four steps move the loss from 0.693 to 0.082 and do not produce a detectable style or perspective change on this panel.

## Direct DPO against the SFT pipeline

Step 24 minus checkpoint 250: full style +1.067 (interval +0.888 to +1.225), first 200 +0.916 (+0.802 to +1.031), first 400 +0.775 (+0.646 to +0.920, n=13). The drafts are 410 words shorter (interval −605 to −223). Perspective is +0.092 (−0.001 to +0.185). Topic coverage, sentence-final completion, citations, and source overlap do not separate.

Step 24 minus the optimized 896-token DPO arm: full style +1.147 (+1.021 to +1.273), perspective +0.196 (+0.089 to +0.306), words −588 (−796 to −374). The matched DPO-after-checkpoint-250 arm remains the closer pipeline on both primary metrics.

Checkpoint 250 followed by the optimized DPO arm, minus checkpoint 250 itself, moves perspective by −0.104 (interval −0.183 to −0.031). Full style is −0.080 (−0.202 to +0.002). The original DPO adapter, the historical eager run from the same starting point, moves full style by −0.067 (−0.121 to −0.023) and perspective by −0.142 (−0.225 to −0.058). Those gains sit on top of checkpoint 250. Direct DPO does not reproduce them.

## Reading

At this recipe, DPO does not personalize unmodified Llama into the checkpoint-250 range. The base model already assigns higher probability to its own rejected drafts than to the authentic articles, and 24 steps at 5e-6 leave per-token probabilities nearly where they started. The stylistic movement in the existing DPO adapters is a continuation of author-specific SFT, not a substitute for it. Repetition stays near zero. New-digit counts stay near 6 for the base and direct arms and near 17 to 19 after checkpoint 250. Source overlap does not rise under direct DPO.
