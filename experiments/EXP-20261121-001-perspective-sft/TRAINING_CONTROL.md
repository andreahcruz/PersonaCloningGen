# Training control

Not run.

The frozen plan, if the inspection had passed, was Arm A: 192 stepped train articles under the title-to-article prompt, plus one authentic excerpt per kept perspective example. The excerpt would have come from the same article, outside the answer sentence, and been trimmed to within two supervised tokens of the perspective answer. Same checkpoint-250 initialization, rank-16 LoRA, AdamW 8-bit, learning rate 1e-5, seed 250, and step count as Arm B. No visits were built, because the inspection blocked training.
