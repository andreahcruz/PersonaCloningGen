# Multitask continuation stopping decision

Date 2026-11-29. Training stops at multitask pass 3, step 12,000. Pass 4 and pass 5 are not authorized. No repair pass, learning-rate change, or new preference set is authorized.

## Decision

The frozen rule in `MULTITASK_DPO_CONTINUATION_CRITERIA.json` fails on criteria A, B, and C. Criterion D does not fail. Criterion E does not fail.

A. Meaningful improvement fails. Pass 3 minus pass 2 is +0.067 on full-article style and +0.122 on perspective. An improvement required a mean of −0.025 or lower on at least one primary metric.

B. Supporting evidence fails. Neither primary interval lies entirely below zero.

C. Preservation fails. Both primary mean differences are above +0.05. Style is +0.067 [+0.002, +0.131]. Perspective is +0.122 [+0.020, +0.223]. These are descriptive safeguards, not a noninferiority test. The accumulated check against pass 2 is the same comparison, because no earlier continuation endpoint had met the rule.

D. Topic coverage mean difference is +0.003 [−0.045, +0.049]. Repetition mean difference is +0.000316 [0, +0.000889]. The frozen stop lines were −0.10 with an interval entirely below zero for topic coverage, and +0.005 with an interval entirely above zero for repetition.

E. Gradients were finite. Shared memory stayed 0. Peak device memory was 15,632 MiB, below 16,000. The learning rate stayed 5e-7. The restored optimizer loaded. The pair hash did not change. Checkpoint 250 and the pass-2 adapter were unchanged.

The pass-3 endpoint is preserved at `experiments/EXP-20261129-001-dpo-multitask-extend/raw/extend/step_12000/`. Recovery checkpoints at steps 9,000, 10,000, and 11,000 were not scored.

## Multitask slot

The multitask candidate for a future independent selection panel remains pass 2, step 8,000, hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

Pass 3 is farther than pass 2 on both primary metrics, and both intervals exclude zero. Pass 3 also loses the style separation from checkpoint 250: that interval includes zero. Pass 2 remains the multitask endpoint whose style contrast with checkpoint 250 excluded zero. Its perspective contrast with checkpoint 250 still includes zero. That unresolved perspective tradeoff is unchanged. More training is not a reason to replace pass 2.

Checkpoint 250 remains formally selected. The independent panel was not scored.
