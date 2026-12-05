# Scaling comparison

The primary contrast is 128-pair standard full-document DPO at step 256 versus 12-pair standard full-document DPO at step 24. Full style is -0.020 [-0.060, +0.021]. Perspective is +0.031 [-0.066, +0.139]. Both intervals include zero. An interval that includes zero leaves the comparison unresolved.

Step 128 agrees in sign and also includes zero: style -0.017, perspective +0.076. The fixed-length windows do not separate the arms once their intervals are included. Word count, citations, source overlap, repetition, and new digits against the 12-pair control include zero. The 128-pair drafts are 782 words against 879, with 8 token-cap hits against 5.

## Preference dynamics

The 12-pair full-document adapter reinforced chosen sequences by +23.9 nats and suppressed rejected sequences by -250.8 nats. The 128-pair adapter at step 256 changed chosen sequences by -12.1 nats and rejected sequences by -288.4 nats. Per-token chosen probability moved from -2.049 to -2.058. Rejected per-token probability moved from -1.425 to -1.868. Scaling this recipe increased rejected suppression and removed the small chosen-side gain seen on the 12-pair run. The preference panel had already reached a margin near 26 by step 32 and was 27.6 at step 256. On-step loss was below 0.001 from step 6, including first visits to pairs the optimizer had not yet trained. The second pass did not reopen the loss.

## Practical comparisons

Against checkpoint 250, style -0.069 [-0.180, +0.005] and perspective -0.032 [-0.133, +0.074] include zero. Against the original 896-token adapter, style includes zero and perspective is worse by +0.110 [+0.018, +0.209]. The original adapter remains the stronger stylistic candidate on this reused development panel. The 128-pair adapter is closer to Llama than the unmodified model is, by -1.219 style and -0.205 perspective, and those intervals exclude zero.

Citation rate at step 256 is 0.125, the same point estimate as checkpoint 250, and the paired difference includes zero. Source overlap is 0.083, matching the 12-pair full-document arm.

## What would be required for a later selection

`research_campaign/FINAL_CANDIDATE_LOCK.json` still names checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Training left that file unchanged. The original DPO directory was not modified. The lock was not edited.

A later comparison of checkpoint 250, the original DPO adapter, and any scaled adapter needs a panel whose source families are outside checkpoint 250's SFT ids, outside this 128-pair set, outside earlier DPO pair ids, and outside the consumed development and confirmation keys. A prompt that has not been scored can still come from a family the model already trained on. All 128 training articles were already in checkpoint 250's blog SFT. The ledger has 1,035 validation or test families outside the development and confirmation keys. That count is only a pool to audit. The 30-topic gold file was not opened, so overlap with that file is still an exclusion that has to be applied before any new panel is built. No independent titles were scored in this phase.
