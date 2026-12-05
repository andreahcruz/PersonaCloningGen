# Resource report

RTX 5070 Ti, 16,303 MiB. One GPU process at a time. Qwen was stopped before Llama training. Packages were not upgraded.

| Stage | Peak allocated | Rate |
| --- | ---: | --- |
| Probe, 1,000 tokens, dropout 0.1 | 7,250.7 MiB | 1.02 s/step |
| Scaled training, four sequential adapters | 10,887.6 MiB | about 44 minutes for 1,138 plus three times 768 steps |
| Full-length generation with Python deflation hooks | about 15.8 GiB used | GPU utilization about 13 percent; long drafts take several minutes |

The hook path is active and correct. It is also the reason generation is slow: each new token runs 96 Python pre-hooks. Training itself fits comfortably in 16 GB at sequence length 1,000.

The EXP-007 pilot peak of 9,364.6 MiB remains the record for that 30-step run. Those adapter files were not rewritten.
