# Resource preflight

RTX 5070 Ti, 16 GB. Before the probe, dedicated CUDA free was 15,767,437,312 of 17,094,475,776 bytes. Host RAM available was 9,861,509,120 bytes. Disk free was 7,643,209,728 bytes.

The training store keeps two optimizer checkpoints and five adapter-only snapshots. That needs about 2 GB, inside the 4 GB floor recorded by `config/preflight.py`. No second training job is launched. Cache release stays at optimizer-step boundaries. A host-RAM stop resumes from the newest complete checkpoint.

The long-document probe trained one step on `blog:2628` (13,494 tokens). Loss was 2.532 and the step took 21.7 seconds. The printed learning rate was 0 because the frozen warmup is 7 steps and the probe horizon is 1 step. The real run uses those 7 warmup steps across 215 updates.
