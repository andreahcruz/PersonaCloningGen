# Context-length benchmarks

Real preference pairs use `blog:236` for the chosen side and its short rejection. Longer rows are the train-split blog at cleaned source line 2628, the same document checkpoint 250 trained at 13,494 tokens. Those longer rows are stress tests. They are not preference pairs. The rejected side is a short prefix of that document. No confirmation or test text was read. Gradients were finite at every length that finished. The zero-margin loss stayed at log(2).

| Length requested | Actual chosen | Actual rejected | Peak allocated | Reserved | Device used of 16,303 | Seconds | Kind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 896 | 896 | 788 | 7,722 MiB | 9,014 | 10,536 | 3.9 | real pair |
| 2,048 | 2,048 | 788 | 8,268 | 8,848 | 11,316 | 7.4 | real pair |
| 4,096 | 4,096 | 788 | 8,845 | 9,664 | 12,144 | 11.0 | real pair |
| 5,137 | 5,137 | 788 | 9,151 | 10,678 | 13,219 | 13.5 | real pair |
| 8,192 | 8,192 | 393 | 10,743 | 12,706 | 14,345 | 20.6 | train-document stress |
| 13,494 | 13,471 | 393 | 14,369 | 16,544 | 15,861 | 86.1 | train-document stress |
| 16,384 | not run |  |  |  |  |  | stopped after the 13,494 result |

Reference time is inside those totals. At 5,137 it was 2.7 seconds of the 13.5. Each row includes the AdamW step.

At 8,192 every recorded counter is inside the 16,303 MiB device, with about 2 GiB of device headroom. At 13,471 tokens the step finished and the device counter stayed at 15,861 MiB, under the reported total, but PyTorch reserved 16,544 MiB, which is past the card. That reservation is the point where shared-memory backing becomes plausible. The step also took 86 seconds. Sixteen thousand tokens were not attempted.

System RAM was not sampled as its own counter. The shared-memory judgment uses the device total, the nvidia-smi used value, and PyTorch's allocated and reserved peaks.
