# Resource report

No training allocation was measured, because training did not start.

Source-anchored extraction loaded the pinned 4-bit instruct model once and finished in 69 seconds. The real-module checks peaked at 5,772 MiB allocated. Host RAM and shared GPU memory were not sampled. No second GPU job ran beside these processes.

The earlier one-shot JSON attempts remain the 87-second, 106-second, and 66-second runs. None of those runs is a training configuration.

The stock Transformers deflation check peaked at 5,618 MiB allocated and finished in about 11 seconds. It did not train.

The span-copying audit did not use the GPU.

