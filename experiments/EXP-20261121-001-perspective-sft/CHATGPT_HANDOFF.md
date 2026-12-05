# Perspective-supervision handoff

Experiment: `experiments/EXP-20261121-001-perspective-sft`. Training did not start. Checkpoint 250 was not modified and was not promoted. The untouched blog test was not used. CharLoRA was not implemented.

1. Forty-three source-backed examples passed the automated filters. The read of the 40-row sample does not treat them as reliable. Passages are verbatim, and several questions are real conditional recommendations. Others do not answer the question, or they quote a guest.
2. Sixty-one of 104 candidates failed the automated checks, 58.7 percent. The inspection then blocked the 43 that remained.
3. Some rows capture a real condition, such as a quota rule or a hiring threshold. The set as a whole does not. Guest quotations and off-answer sentences are common enough that the file is not meaningful perspective supervision.
4. A matched two-arm continuation was specified and was feasible on this machine. It was not feasible on this dataset. The inspection failed the pre-training gate.
5. Neither arm ran. No optimizer step was taken.
6. Authorial perspective was not measured, because there are no new drafts.
7. October style was not measured.
8. Transfer to title-only generation was not tested.
9. Dear SaaStr and conventional drafts were not compared. The frozen topic file has 10 Dear SaaStr and 14 conventional titles in each of the 24-topic stages, because only 20 eligible Dear SaaStr validation rows remained after earlier panels.
10. CharLoRA is not justified. The blocker is the perspective data. There is no measured interference between a perspective loss and the blog loss, and no evidence that a second LoRA factor would repair bad question-passage pairs.
11. Yes. Checkpoint 250 remains the reference. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
12. The next step is a human-audited set of Dear SaaStr answers in which a person checks that the passage is Jason Lemkin’s own recommendation and that it answers the question. Another local-model annotation pass, APR third-person paraphrases, and CharLoRA do not fix that gap.
