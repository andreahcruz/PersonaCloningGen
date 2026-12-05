# Resource report

One GPU process ran at a time. The 60-step fine-tune peaked at 15,700 MiB allocated. The first checkpoint write failed because C: was full. The completed state dict is on D:. Host RAM was not separately logged. Throughput was 60 steps in well under a minute after the model loaded.

Checkpoint 250 was not loaded. The three preserved DPO adapters were not retrained:

- 12-pair base rejection `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`
- checkpoint-250 rejection `e04518acc68d055547043fb01216bce3bab5f945f12257a380003e0ccc4712e9`
- 32-pair `a0223737ab79cc7c256da1d28a9b6f937d072b6a2a5e25a535049d95481296d9`

No independent confirmation panel is available. The 64-pair experiment was not launched.
