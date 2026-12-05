# Resource and runtime

RTX 5070 Ti, 16 GB. Before launch, dedicated CUDA free was 15,767,437,312 of 17,094,475,776 bytes. Host RAM available was 11,632,992,256 bytes. Disk free was 5,818,327,040 bytes. No second training job was started.

The trajectory wall time was 4.09 hours, including host-RAM stops at steps 25, 171, 265, 349, 480, and 644 and the nine screen evaluations. The 32-prompt confirmation for step 429 took 8.1 minutes and reused the checkpoint 250 and one-epoch generations. Resumes kept the 644-step cosine schedule. Two optimizer checkpoints were kept. Adapter snapshots were kept at the nine screen steps.
