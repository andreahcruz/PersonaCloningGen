# Compute budget

Machine: Windows workstation, RTX 5070 Ti, 16 GB VRAM, about 32 GB host RAM. One GPU job at a time. No overnight run on a dataset that has already failed its content gate.

| Job | Fits this machine | Rule |
|---|---|---|
| Inference on checkpoint 250 or the base 4-bit snapshot | Yes. The 64-draft test used this GPU. | Validation titles only. Resume by row. |
| Wegmann embedding of the train-only index | Yes, if the checkpoint is a small encoder. | Do not start until the file is local and its hash is recorded. |
| CharLoRA, a new SFT run, RAFT, or DPO | Only after a RAM and VRAM preflight. | Do not launch beside another training job. Checkpoint every save step. |
| Full LightRAG rebuild | Not this wave. | The partial store stays as it is. |
| Missing-paper methods | No GPU. | Reading a PDF is the whole step. |

This session used no GPU. The Wave A generation was not started.
