# Supervision yield

29 of 456 candidates, 6.4 percent, were marked semantically neutral by one reader. The unique strings number 26. All of them come from the eight frozen documents. Qwen config B has the highest rate, 12 of 54. The span-copying pipeline contributed none.

That is not a useful diagnostic corpus. The protocol below asks for 100 statements from at least 30 train documents, then a blind check of 30 statements by a second reader. This set fails both the count and the second-reader requirement.

No further candidate generation was started. No diagnostic LoRA was trained. The Transformers and PEFT deflation path remains available for a later pilot that has passed the protocol.
