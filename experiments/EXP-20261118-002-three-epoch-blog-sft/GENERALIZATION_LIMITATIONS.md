# Generalization limits

The longer schedule and the extra two epochs changed together. A lower training loss at step 644 is not evidence that three epochs are the right horizon.

The eight-prompt screen is too small to rank nearby checkpoints confidently. The 32-prompt suite is the confirmation, and it was run for step 429, not for every screen milestone. Step 500 remains an eight-prompt observation.

The test sample from the one-epoch experiment was never generated there, and it was not generated here. It is still unused. It was not used to choose step 429 or to reject it. Spending it after a failed validation confirmation would be another selection pass.

These validation families are unseen by the new adapter's supervised updates. They are not evidence about independence from the base model's pretraining. October 2026 was not rerun. The EXP-20261117-006 all-blog adapter was not used as a baseline.
