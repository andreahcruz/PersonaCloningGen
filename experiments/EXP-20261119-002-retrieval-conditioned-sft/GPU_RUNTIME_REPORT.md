# GPU runtime

Hardware was the local RTX 5070 Ti, 16 GB, with Unsloth on Xformers. Flash Attention 2 was unavailable, the same condition as the earlier crossover. No second GPU job was started, and unrelated applications were left running.

Training used the host-RAM guard: stop after three logs under 1 GiB, and release Unsloth’s gradient-checkpoint buffers when free RAM falls under 4 GiB. That release let the late Arm A steps finish in one process. Arm B’s longer prompts still leaked host RAM. The recorded finishing segments are 611.8 seconds for Arm A after step 35 and 551.8 seconds for Arm B after step 44. Those figures are the last process only. Both arms reached global step 60 and wrote the snapshot hashes in `CHECKPOINT_MANIFEST.md`.

Generation then ran all 648 drafts in one chain, development before confirmation, and exited 0. The process started at 2026-11-20 03:26:43 UTC and ran for 17,840,548 ms, about 4 hours 57 minutes. Decoding was temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2008 new tokens, with one frozen seed per topic. Early in that job, free host RAM was about 7.7 GB of 31.2 GB. The generator did not hit the training RAM floor.

The mask audit, the groundability audit, and both scoring passes were CPU work. No paid API was called. The local blind judge was not started.
