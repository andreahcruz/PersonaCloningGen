# Exploratory comparison protocol

Written before the checkpoint-250-rejection training and before any new generation.

This is not an independent validation panel and not a selection screen. The 24 development titles were already used to score the base-rejection adapter. Confirmation topics and the 32-topic test stay closed. Checkpoint 250 stays selected.

The new adapter is trained from checkpoint 250 on the existing 12 checkpoint-250 rejections. Beta 0.1, learning rate 5e-6, 24 AdamW steps, maximum length 896, and the same prompt masking as EXP-20261124-001. The continued-SFT adapter from that experiment is the control because it used the same chosen articles, initialization, learning rate, and step count. It is not retrained.

Evaluation, if training succeeds, uses the chat title instruction, temperature 0.7, top_p 0.9, repetition penalty 1.15, 2008 new tokens, and the frozen topic seeds. Paired intervals use seed 298.
