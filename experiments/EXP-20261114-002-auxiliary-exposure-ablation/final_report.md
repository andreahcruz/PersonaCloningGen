# Auxiliary-exposure ablation

Checkpoint 250 remains the primary adapter. The new adapter is `d5bed69c231e1491a86092fc131fa74aa4d2202b7d2c743ed4a83780c6f63637`.

## Dataset

All 1,600 complete-article rows are identical to the frozen token-mean plan, including every EchoSign and Adobe Sign article. The run replaced 49 openings, 33 continuations, 4 X posts, and 3 LinkedIn posts. Task counts stayed 1,600 / 800 / 600 / 700 / 300. Validation and test documents stayed out of training.

Supervised tokens moved from 2,986,457 to 2,979,671. Sixty-nine of the 89 replacements are extra short views of documents already used as complete articles. Twenty are documents that were not complete-article visits. That is a confound: the run removed the EchoSign auxiliary visits and also added other auxiliary visits.

## Training

Fresh rank-16 QLoRA, token-mean loss, 250 steps, resume from none. Status PASS. Validation loss: 3.589, 2.883, 2.774, 2.722, 2.706, 2.702 at steps 0, 50, 100, 150, 200, and 250. Train time 3,884 seconds, 767 supervised tokens per second, 2,979,671 supervised tokens. Peak GPU 11,981 MiB. Minimum available RAM 164 MiB. Minimum free disk 12.8 GiB. Peak commit fraction 0.69.

## Comparison

October scoring reused the frozen suite and the stored checkpoint 250 answers. Writing quality stayed off because the injection check was not passed. Distinct counts are 6 articles, 6 openings, 1 X prompt, and 1 LinkedIn prompt.

The generic X answer still begins “So I had,” with a CEO-interview story and no EchoSign. The generic LinkedIn answer still begins “So I had” and mentions Adobe, without the EchoSign CEO-job script. On the six stored LinkedIn topics, “So I had” remains in 4 of 6 for both adapters. EchoSign remains in 1 of 6 ablation answers and 2 of 6 checkpoint 250 answers. On the six X topics, “So I had” remains in 1 of 6 for both.

Article style distance rose by 0.078 on average, and the paired interval includes zero. Article completion is 2 of 6 versus 3 of 6. Article length-cap stops are 4 of 6 versus 3 of 6. Copy failures stay zero. Opening perspective distance rose by 0.160, and the paired interval is 0.022 to 0.304, so that distance moved away from the author.

## Decision

Removing EchoSign and Adobe Sign material from the auxiliary visits did not remove the irrelevant autobiographical opening. Long-form style was not improved, and opening perspective moved away. Keep checkpoint 250. Keep this adapter as a negative result.

The next causal test, not started, is the complement: hold out the 82 complete EchoSign and Adobe Sign articles and replace them with other eligible complete articles, leaving the original auxiliary visits in place. This run says those auxiliary visits are not required for the “So I had” opening.
