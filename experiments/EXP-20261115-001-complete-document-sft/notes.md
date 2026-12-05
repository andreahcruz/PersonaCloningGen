# Notes

Question: does one complete-document SFT run, with no openings or continuations, produce a closer author-style adapter than checkpoint 250 without an unacceptable loss in usable generation?

Held fixed: Llama 3.1 8B Instruct 4-bit revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec, the rank-16 QLoRA settings, the original one-line instructions, the October evaluator, and checkpoint 250.

Changed together: supervised tokens, optimizer steps, cosine horizon, document repetition, complete-article coverage, and six short X rows.

The training run passed. The selection rule retains checkpoint 250. Available RAM reached 181 MiB during the last steps. The worker still exited 0, and the step-164 reload check matched the validation loss.

No second training run was started.
