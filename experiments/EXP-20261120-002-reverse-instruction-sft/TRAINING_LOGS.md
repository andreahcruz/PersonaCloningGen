# Training logs

Both arms started from checkpoint 250 and used the same 1,829 articles. Supervised tokens are 2,242,959 in each arm. Prompt tokens are 124,542 for Arm A and 242,169 for Arm B.

Arm A finished in one process. Wall time 4,814 seconds. The logged training loss for that full run is 2.044. Final hash `2d3444ee98cf512142d3c5ade4cbd442af1d056d4e43ac0c2573899f00f00686`. Record: `metrics/training_arm_a.json`.

Arm B stopped when free host RAM stayed under 1 GiB, first at step 59 and again at step 87. Each resume continued from the saved optimizer, scheduler, adapter, and RNG state. The last segment reached step 115. Its Hugging Face aggregate, 0.460, covers only steps 88–115. The earlier segment aggregates are 2.125 and 0.664. Those three numbers are not a 115-step loss and are not comparable to Arm A’s 2.044. The last logged steps on both arms are near 2.0. Final hash `97d8a2b3bd13247160b9c8db0680574e49c683909a809898f6711a03d390f0ba`.

Checkpoint 250’s hash was unchanged at the end of Arm A and at the end of Arm B.
