# Retrieval groundability audit

Notes are four blog passages from `lemkin_train_only`, embedded with `nomic-embed-text` on CPU. Each passage is dropped if it is the target document, the target family, or shares an 8-word sequence with the target body. The same notes are stored in `FROZEN_RETRIEVAL_NOTES.jsonl` and used for both training arms. Arm A does not show them.

## Concrete figures

842 of 960 targets contain a money string or a percentage. In 486 of those 842 (57.7%), at least one of those strings also appears in the four notes. The predeclared gate was 25%. The mean share of a target’s own money and percent strings that appear in its notes is 16.1%. The notes sometimes contain a figure from the article. They do not contain most of them.

Median overlap between non-trivial title words and the notes is 0.67. The passages are on the same subject more often than they are a reconstruction of the article.

## What this does and does not support

The gate passes, so the matched continuation is a real test of whether showing these notes during training changes later behavior. It is not a test of reconstructing the article from sufficient evidence. Most numeric details in the target remain absent from the notes, and the loss still asks for the whole article. A model can fit that loss by ignoring the notes.
