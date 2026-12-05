# Next fine-tuning experiment

Do not start it in this run. No adapter was promoted.

## What the errors were

The dominant measured failure is not a missing name mask.

- With retrieval off, checkpoint 250 still emits on the order of 3 to 9 money strings per draft that are absent from the title. Seed 43 and blog 215 do the same. These are unsupported quantities, not proven falsehoods, and they are the bulk of the lexical flags.
- Dense notes do not reliably remove those quantities. The paired money differences on 24 topics include zero.
- The same notes make October style and perspective worse for every adapter, with intervals that exclude zero. Most of those drafts do not copy a 12-gram, so the style loss is not only plagiarism.
- A minority of drafts copy the notes for a long span (maxima 93 to 214 twelve-grams). The model sometimes treats retrieval as a document to continue.
- Name spans did not show a stable drop for checkpoint 250. The detector also flags headings. A real named-role error exists in the saved-draft audit (Harry Stebbings described as CPO at Bessemer). It is not the largest counted class.
- Style excerpts did not repair voice and made perspective worse for checkpoint 250 and seed 43.

Name masking would delete person-name targets in the loss. It would not teach the model to use a note block, and it would not stop invented percentages, dollar amounts, or the style shift that appears when notes are present. Masking is a later ablation if names remain after the model conditions on evidence.

## The experiment to run next

Retrieval-conditioned blog SFT from checkpoint 250, with copied spans masked, against a same-budget control that sees the same notes and does not mask.

- Start weights: checkpoint 250, `11af8df6…e6ed`. Do not start from seed 43, step 215, or step 429.
- Data: the 1,829 train-only blogs already frozen for EXP-20261118-001. For each target, retrieve four chunks from `lemkin_train_only` with the same filters used here: not the target id, not its group, and no 8-gram overlap with the target body. Cache the chunks before training.
- Arm A, control: the prompt is the title plus those notes, and the loss is the usual assistant-only token mean on the full target article. 60 steps, learning rate 1e-5, the checkpoint-250 optimizer settings otherwise, one seed.
- Arm B, the intervention: identical, except target tokens that sit inside a 12-gram also present in the notes are ignored in the loss. Everything else about the batch, notes, and step budget stays put.
- Do not add the style-excerpt condition to this training run. Do not use the final 16+16 test. Do not use validation articles as targets.
- Eval: the frozen confirmation 24, retrieval off and dense, plus the screening 12 as a secondary look. October style and perspective, unchanged code. The lexical diagnostic in this experiment, unchanged thresholds. Report paired intervals against checkpoint 250 with no retrieval, which is the reference to beat or hold.
- Stop rule: if arm B’s retrieval-off style mean is more than 0.05 worse than checkpoint 250, do not continue it. A run that only looks better in the dense condition because it copies is a failure even if the 12-gram rate falls.
- Success worth a later, separate confirmation: dense style no longer shows an interval entirely above zero against that arm’s own retrieval-off drafts, unsupported money does not rise, and long-copy drafts (more than 20 shared 12-grams) are fewer than in this experiment’s checkpoint-250 dense cell (4 of 24).

That isolates one change: whether refusing to supervise copied spans, while still showing the notes, keeps the no-retrieval voice and reduces note-pasting. It does not claim to remove invented numbers. If money strings are unchanged after this, the following cell is an extractive target (the model may only introduce a number that occurs in the notes), not a name mask.
