# Annotation instructions

The files in this directory stay local. Do not upload them and do not send them to a paid API.

A new annotator uses only the `*_annotation_input.jsonl` files. Those files contain the source text and the instruction. They do not contain earlier model outputs.

The matching `*_audit_with_candidates.jsonl` files are for someone reviewing the old failures. They include the previous statements and the labels from `EXP-20261123-006`. Reading them before annotating will bias the new labels.

## EDITORS

`editors_annotation_input.jsonl` has the eight frozen train documents, the first 700 words, the recorded authorship field, and the Appendix G.1 instruction. `blog:1` is the HappyFox guest post. Do not give Shalin Jain's quantities to Jason Lemkin. Opinions stay attributed. Questions stay questions. Write the response in the shape of `annotation_response_schema.json`.

## TinyStyler

`tinystyler_annotation_input.jsonl` has eight train spans. Write one paraphrase that keeps every fact. The history file's previous paraphrases were rejected and are not examples to copy.

## RAFT

`raft_annotation_input.jsonl` has eight train sentences. Write one question that the sentence answers, and an answer that quotes the sentence and includes every figure in it. Do not use a URL fragment as a figure. The history file shows the rejected questions.

Return labels as `neutral_correct`, `correct_styled`, `incorrect`, or `uncertain`. Uncertain is not a training label.
