# Resource preflight

The training script refuses to load the model unless dedicated GPU memory has 8 GiB free. Host RAM must have 6 GiB free after the base model loads. The first launch had 7.84 GiB before the import. The resume attempt had 6.93 GiB after the load. The 1 GiB floor still stops training if memory stays that low for three readings. The EXP-20261116-003 probe, on this same 16 GB RTX 5070 Ti, still had about 5.8 GB dedicated free during a 5,023-token step and about 15 GB host RAM free before the long-document work. Cache release still runs only after an optimizer step. The first segment stopped at step 33 when host RAM fell to 0.95 GiB while dedicated GPU memory still showed about 5.9 GiB free. Reserved CUDA memory had climbed with the long documents. Resume also releases that cache when host RAM is under 4 GiB and at least 1 GiB is reclaimable. The 1 GiB host-RAM floor remains.

Labeling currently holds `qwen2.5:14b` on the GPU. Training waits until that process is finished and the 8 GiB free check passes. No other process is being closed, and no Windows setting is being changed.

Resume does not repeat a finished checkpoint. The newest `adapter/checkpoint-*` directory is the restart point when its optimizer, scheduler, and RNG files are present and its step horizon matches the frozen schedule.
