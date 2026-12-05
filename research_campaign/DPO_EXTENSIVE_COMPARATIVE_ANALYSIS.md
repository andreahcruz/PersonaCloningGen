# Extensive DPO comparison

Three authorized production runs are complete. No further training run is started. The development panel has been reused throughout, so none of these intervals selects an adapter. Checkpoint 250 remains the locked candidate. Its hash is `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

## What each run did

The 5e-7 128-pair run used the frozen 128 pairs. Loss stayed above 0.001 until step 41. Step 256 style versus the 5e-6 run was +0.011 [−0.026, +0.047], and perspective was −0.051 [−0.165, +0.077]. Both include zero. That run locked the learning rate. Hash `4a701cba0120e5a6c719347eef87e58d420bfd507adcc238e125e0a75f2648d0`.

The full-blog run trained 1,577 families for 3,154 steps at that rate. Dataset hash `10e0fe581cd0e97bd6aa74323240063f3ba2336a44bc053905faa6109e2977fd`. Pass 1 perspective versus checkpoint 250 was −0.115 [−0.212, −0.024]. Pass 2 versus pass 1 on perspective was +0.106 [+0.026, +0.203]. The second pass was farther from the author. Pass 2 style and perspective versus checkpoint 250 include zero. Pass 1 hash `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95`. Pass 2 hash `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4`.

The multitask run trained the 4,000 executed checkpoint-250 examples for 8,000 steps. Dataset hash `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. Pass 2 style versus checkpoint 250 was −0.119 [−0.240, −0.037]. Perspective was −0.100 [−0.210, +0.011] and includes zero. Pass 2 versus pass 1 on perspective includes zero. Pass 1 hash `29f93e77481acb1e1dc2b3ea18ca5205ad0f430e68a0f68fdfd940c956bb5875`. Pass 2 hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

## Reading

More preference data did not by itself improve the second endpoint. The blog second pass gave back the first pass's perspective separation. The multitask second pass did not establish that same give-back, and it is the only extensive endpoint whose full-article style interval versus checkpoint 250 excludes zero. That style result sits on the reused development panel. Perspective versus checkpoint 250, and style versus the original 12-pair adapter, still include zero.

The comparison does not isolate task diversity. The blog run saw 1,577 pairs twice. The multitask run saw 4,000 pairs twice, with openings, continuations, and two shared social prompts. Token exposure, the X length imbalance, and the 81.3% X rejection cap all differ. Blog scores are not a social-writing result.

The original 12-pair adapter remains the earlier endpoint whose style and perspective versus checkpoint 250 both excluded zero on this panel. Those intervals were −0.067 [−0.121, −0.023] and −0.142 [−0.225, −0.058]. That panel was already reused when those numbers were measured.
