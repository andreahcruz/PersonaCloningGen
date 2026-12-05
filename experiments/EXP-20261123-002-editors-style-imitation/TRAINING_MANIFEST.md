# Training manifest

No diagnostic stage and no style-adapter stage ran.

The launch condition was a passing reading of the frozen audit sample. Attempt 3 still truncated one document, invented the year 2022 in `blog:2215`, and returned more than eight statements for five of the seven parsed documents. The job was not started.

The paper settings that would have applied after a passing audit remain recorded in `METHOD_FIDELITY.md`: query, key, and value targets; rank 8; alpha 16; dropout 0.1; `k = 8`; diagnostic training for two epochs; style-imitation initialization at zero for eight epochs; maximum length 1,000; learning rate `2e-4`; warmup ratio 0.05; weight decay 0.01. The paper’s batch size 12 and gradient accumulation 2 were not copied, because no training configuration was launched. There is no checkpoint to resume.
