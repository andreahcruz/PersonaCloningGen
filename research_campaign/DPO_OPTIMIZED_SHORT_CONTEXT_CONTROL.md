# Optimized 896-token control

Arm `short_896` is the same 12 pairs, the same ceiling, and the same optimizer schedule as the eager replay in `EXP-20261126-002`. The loss path is the one audited in `EXP-20261126-006`: 1,024-token chunks, cuDNN attention, sequential backward, gradient checkpointing left active. Dropout is 0, so the replay seeds 299 and 301 do not change the update. This arm was trained anyway so the implementation change and the full-document change are not the same comparison.

## Trajectory against the eager replay

Step 1 matches the replay scalar exactly: loss `0.6931471824645996`, margin 0, adapter L1 from initialization 209.01. The sequence log probabilities do not match the archived eager cache. The largest absolute gap is 2.399 nats (`blog:929` rejected). Mean absolute gap across the 24 reference values is part of the same file; the maximum is the figure that matters. Those gaps are the attention-backend difference between the archived default-SDPA cache and the cuDNN path. Inside this arm the reference was recomputed with cuDNN, so the step-1 margin is still 0.

After that step the scalar losses stay close. The largest loss gap on any of the 24 steps is 0.029, at step 2 (`blog:236`, 0.313 versus 0.343). From step 6 on, both losses print as 0.0005 or smaller and the gap is below 0.0002. The largest on-step margin gap is 0.55 nats, at step 21, against margins of about 20. Preference accuracy agrees on all 24 steps: incorrect on step 1, correct after that. Gradient norms differ by 6.8 at step 2 (90.3 versus 97.2) and then both fall to numerical noise. Adapter L1 at step 24 is 1,305.0 versus 1,308.2 for seed 299. The hashes are different. The weight movement is not.

Panel log probabilities, compared at the saved steps, differ from the eager replay by at most 3.90 nats on a single sequence and by 1.07 nats on average. That is the same scale as the reference-cache gap, not a second divergence that grows with the 24 steps. The implementation change moves individual sequence log probabilities by a few nats and leaves the loss, the accuracy, and the size of the adapter update in the same place.

## Resources

Across the 24 short steps: peak allocated 7,774 MiB, reserved 9,616 MiB, device used 11,133 MiB of 16,303, shared GPU memory 0, system RAM 20,334 MiB. The 24 steps took 73 seconds. Reference construction took 12.0 seconds. Every gradient was finite. Optimizer state was initialized and saved with each checkpoint. No shared-memory fallback.

Checkpoint hashes, `metrics/short_896_identity.json`:

| Step | Adapter SHA-256 |
| --- | --- |
| 6 | `d57aa6e1b4d1f9881ab350ad0011b7d05f35bd508c94002594e167ff289ab317` |
| 12 | `f11343d67ea16b6b07929e062506c2bf19a623bc9a003715cedd77289f710ef7` |
| 18 | `dc875f7fcd8969aea783bb8f87ce28d5e090dee2c9c88b9492eaa9218ab324e9` |
| 24 | `a6ce982d6503a2e2fc2d8cff0e3912542418b770107eaafce0d4dba772730c63` |

## Generation

On the 24 development titles, optimized step 24 minus the eager replay step 24 has a full-style difference of +0.003, with a 95 percent interval from −0.033 to +0.039. Perspective is −0.002 (−0.089 to +0.086). Word count is +17 (−206 to +245). Sentence-final completion is 8 of 24 in both arms, difference 0. Topic coverage, repetition, citation artifacts, source overlap, and the token cap all have intervals that include zero. Step 12 has the same pattern: the largest style gap is +0.049 and its interval still includes zero. The archived replay step 12 only contained the first eight titles, so the other sixteen step-12 drafts were generated from the frozen seed-299 adapter for this comparison. They are marked in `raw/generations.jsonl`.

The chunked path does not materially change the loss trajectory or the development drafts. The step-24 files are still different hashes. Checkpoint 250 stays selected.
