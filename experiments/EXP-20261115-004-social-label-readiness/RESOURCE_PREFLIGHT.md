# Host RAM and GPU preflight

No training job should be started from this directory. These figures are the constraints a later authorized run has to meet. They come from Design A, `experiments/EXP-20261115-001-complete-document-sft`.

Design A ran 164 steps and 2,190,077 supervised tokens in 2,960 seconds, about 740 supervised tokens per second. GPU peak was 11,281 MiB of 16,303. Host RAM available fell to 181 MiB. The run still exited 0. RAM, not GPU, was the binding constraint. The longest articles in a later blog file are the same articles.

Before any later launch:

- Available host RAM at start at least 8 GiB, with no other large model loaded.
- GPU used under about 4 GiB. A Windows desktop baseline near 1.7 GiB is expected. Another resident model is not.
- Free disk at least 20 GiB. A checkpoint pair of adapter and optimizer is about 190 MB, and several are kept.
- Context length stays 16,384. Do not shorten it to make the allocator fit.
- Stop the run if available RAM stays under 1 GiB. Do not keep stepping through that condition.
- The cosine horizon is the step count of that file, not 250 and not 164. Warmup is `ceil(0.03 * steps)`.

A blog-only file near 2.10 million tokens would take about 47 minutes at the Design A rate. A file that also included the 445,009 topic-eligible social tokens, if they were all accepted, would be near 2.54 million tokens and about 57 minutes. Neither file is authorized. The RAM floor can be hit late in a run that looked fine at step 1, so a short estimate is not a safety argument.
