# Checkpoint manifest

Both seeds were loaded from checkpoint 250, safetensors SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. That file was unchanged after training. The original DPO directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` was not written.

The two seeds produced the same adapter and the same optimizer state. The RNG files differ because the seeds differ. Those RNG states were not used by dropout, pair order, or sampling.

| Step | Adapter directory SHA-256 | Optimizer SHA-256 |
| --- | --- | --- |
| 6 | `0c7ae33f79f7fcc24bea8f2153fb29bdabcee4eed154b2018e261f18795e2360` | `9f4c4fe7744f0e43473ef38bbd04048679cb5b35b9c9a5f6211e7a1f863f3319` |
| 12 | `a55e820c200abc8d7b29549131d9ba6a590f8e0dc85cd79c25a56401168e61b6` | `ce19f971829a5d0543950b1dc4fccbd775ab12be1dfe2ad40dbd96ad62a41658` |
| 18 | `c6edc4a6405b30f3849152d2340f07737434d220d85af5dc1faaed9a364166b8` | `d38fdd718083ac2046410188783412174b44cf1f4faf23208241be9d10913179` |
| 24 | `d1e1811a909b19fe9686b4ce75ea77fad4532ecece44c3aba6a9fea8906e54dd` | `6b24a21350b32cd89e3eee76bd450d7aeb3172707748fe3a8483ffc4d2aa22ab` |

The step-24 safetensors file, separate from the directory hash, is `ccac208908e29e37dc91478308819145cd36e9ff8f9bdc3d2c0efbbb9edb913a`. Each directory also contains `optimizer.pt` and `rng.pt`, so training can be resumed from that step.
