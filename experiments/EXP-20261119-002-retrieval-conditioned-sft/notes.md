# EXP-20261119-002 retrieval-conditioned continuation

Question: can a 60-step continuation that shows checkpoint 250 the same train-only notes learn to use those notes at inference without the style and perspective damage seen when the notes are added only at inference?

Held fixed: 960 visits, order, seed 250, AdamW 8-bit, learning rate 1e-5, weight decay 0.01, cosine schedule, warmup ratio 0.03, clip 0.3, and the factual-restraint sentence. The 12-gram mask was audited and rejected because it would have masked zero tokens. The final blog test was not opened. Checkpoint 250 was not modified. Neither new adapter is promoted.

Both arms reached step 60. Confirmation scoring used 48 new validation topics and the frozen October style distance. Arm B’s full-draft style under the notes is closer than Arm A’s, and the paired interval excludes zero, but the interval is wider than the predeclared 0.05 band and the first-200-word style contrast includes zero. Unsupported money strings are higher for Arm B. Copying of the notes is lower. The verdict is no demonstrated improvement. Checkpoint 250 stays the reference.

Logged step losses for the two arms differ by about 0.001 on average. Hugging Face’s resumed aggregate loss is not that comparison. Host RAM stopped Arm A at step 35 and Arm B at step 44; both resumed and finished. Generation completed 648 drafts.
