# Previous one-epoch run

Source: `experiments/EXP-20261118-001-controlled-blog-sft`.

The executed run used the frozen manifest `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`: 3,430 visits, one pass, 215 optimizer updates, microbatch 1, gradient accumulation 16, and a fresh rank-16 QLoRA. Peak learning rate was 1e-4 with a 7-step warmup. Checkpoint 250 was not the initialization.

Training loss fell from 2.318 over steps 1–50 to 2.025 over steps 151–215. Validation style was worse at step 50 (+0.082 versus checkpoint 250, and the interval was above zero). By step 215 the pooled differences were −0.008 style [−0.080, 0.073] and −0.024 perspective [−0.115, 0.069]. Both intervals include no difference. No checkpoint met the predeclared improvement rule. The frozen test sample was not generated.

This is not sustained deterioration through the first epoch. Style moved back toward checkpoint 250 after the early checkpoint, and the endpoint is inconclusive. A longer schedule can still show whether more exposure helps. The three-epoch run below uses that evidence only as the reason to proceed. It does not use a test result, because none exists.

The one-epoch adapter `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702` and its snapshots stay in place. Checkpoint 250 stays `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
