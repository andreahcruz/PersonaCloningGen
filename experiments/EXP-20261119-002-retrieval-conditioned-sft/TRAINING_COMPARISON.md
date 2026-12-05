# Training comparison

Both arms continued checkpoint 250 for 60 optimizer steps on the same 960 visits, the same order, and seed 250. Arm A saw the title plus the shared factual-restraint sentence. Arm B saw that same prompt plus the four frozen train-only notes. No target tokens were masked. Arm B was not initialized from Arm A.

The logged step loss is the comparison. Hugging Face’s resumed `train_loss` (0.840 on Arm A, 0.539 on Arm B) averages only the last process and is not the 60-step loss. The per-step logs stay near 2.0 on both arms. Mean logged loss is 2.0058 for Arm A and 2.0050 for Arm B. The mean of Arm B minus Arm A across the 60 paired steps is −0.0009, and the largest absolute step gap is 0.0114. Step 1 was 2.0081 versus 2.0073. The notes did not move the optimization path.

Each arm’s supervised-token count under the chat-template contract is 1,101,140. Checkpoint 250’s adapter hash is still `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

Host RAM, not GPU memory, interrupted both trajectories. Arm A saved step 35 and resumed to step 60. Arm B saved step 44 and resumed to step 60. The primary weights are the step-60 snapshots. Steps 20 and 40 were not evaluated.
