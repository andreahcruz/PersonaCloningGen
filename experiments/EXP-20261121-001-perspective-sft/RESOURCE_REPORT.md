# Resource report

Passage selection and the audit used the system interpreter and did not load the model. Question proposals used the local 4-bit Llama 3.1 8B Instruct on the RTX 5070 Ti, greedy, 104 passages. The first proposal pass was stopped because the stance field was a category label. The second pass finished. No training process was started. Host RAM and the 8-hour budget were not consumed by an optimizer run.
