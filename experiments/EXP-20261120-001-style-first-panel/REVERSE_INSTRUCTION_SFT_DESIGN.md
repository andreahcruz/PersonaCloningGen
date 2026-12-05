# Reverse-instruction SFT design

This design is not authorized to launch. No training command is included. Panza is not in the local library, so this comparison follows the requested arms rather than an unread paper's recipe.

## Question

Does pairing each authentic article with a frozen instruction that states the topic, the intended argument, the audience, and the rhetorical structure produce a closer authorial draft than the same articles trained from the title alone?

## Arms

Both arms start from checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Same 1,829 train-only blog visits or a newly frozen subset of those visits, same order, same seed, same optimizer, same step budget, same maximum sequence length, and the same assistant-only loss on the authentic article. The article tokens are the target in both arms. No validation or test family is in the file. The all-blog adapter remains excluded because it trained on those families.

| Arm | User turn | Target |
| --- | --- | --- |
| Control | `Write a blog post in the style of Jason Lemkin about: {title}` | Unchanged article |
| Treatment | The title plus four frozen fields: topic, intended argument, audience, rhetorical structure | The same article |

One field changes. The treatment does not add retrieval notes, a persona JSON, a format YAML, or a quoted paragraph from the target.

## How the instructions are built and audited before any training

Build the four fields from the train article with rules that cannot copy a 12-word span from the body:

- Topic: the title, already the control prompt.
- Intended argument: one sentence naming the contrast the article's own early sentences mark with but, however, instead, or rather. If no contrast cue exists, the row is dropped from both arms so the files stay matched. The sentence is written as a label, not a quotation.
- Audience: a closed label, founder or executive or employee, taken from the title's addressee when it is explicit and otherwise recorded as unspecified. Unspecified is allowed. It is not filled from the body.
- Rhetorical structure: a closed label counted from the article, such as question-then-answer, contrast-then-advice, or narrative-then-number. The label is the count, not a paraphrase of a paragraph.

Freeze the instruction file. Then audit, and stop if any check fails:

- No 8-word sequence from an instruction occurs in its target article.
- No validation or test group id appears.
- Control and treatment have the same ids, the same order, and the same target hash.
- A sample of 30 instructions is readable as an instruction rather than as a shortened article. If a row reads as a summary of the conclusion, drop that id from both arms and record it.
- The audit counts and the instruction hash are written into the experiment before the first optimizer step.

The loss sees the article either way. The instruction must not be a disguised copy of the article, or the treatment only shortens the prediction.

## Evaluation, still not launched

Development prompts stay the family-disjoint validation slice. The untouched 16+16 test file stays unused until a later confirmation, and only once. Score October style, first-200-word style, perspective, topic Jaccard, local coherence, and 12-gram copying against the instruction. Do not average them. A pass is an October style improvement of at least 0.05 whose interval excludes zero, with the first-200-word interval not lying above +0.05, on the development set, then the same rule on a confirmation slice that this inference panel did not use to pick a prompt.

Retrieval stays off for this comparison. A retrieval arm would change a second factor.

## What this design refuses

CharLoRA, DPO, another epoch of the current title-only loss, name-masking mixed into the same run, and any use of the final test as a tuning set.
