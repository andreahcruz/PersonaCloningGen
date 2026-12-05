# Prospective model selection

Checkpoint 250 stays the selected foundation. That is a status, not a claim that it won every comparison.

## What is selected now

The selected foundation is checkpoint 250. Later DPO runs start from it, and the standing selection has not been replaced. It is also the strongest SFT model measured on the locked 24-title contract. A separate October Relabeled SFT arm was not scored on that contract, so it cannot be ranked here.

The leading DPO candidate on that same panel is the original 896-token adapter. Against checkpoint 250 its style difference is -0.067 [-0.121, -0.023] and its perspective difference is -0.142 [-0.225, -0.058]. Both intervals exclude zero and favor the adapter. Full-document DPO and length-normalized DPO do not separate from checkpoint 250 on style, and they do not separate from the original adapter either. They are exploratory results, not a replacement for that candidate.

The development panel has been reused across these runs. A gain on it is evidence about these 24 titles. It is not, by itself, a promotion.

## Why checkpoint 250 remains selected

The original adapter's style gain is real on the consumed development panel. Promoting from that panel would treat a repeatedly analyzed development set as a final test. The selection rule that kept checkpoint 250 is not rewritten after the fact. Until an unused evaluation set is scored, checkpoint 250 remains the foundation and the original adapter remains the leading DPO candidate under review.

## A rule for a later decision

Apply this only to a future comparison, on titles that are not the consumed confirmation set and not the 30-topic file.

1. Authorial style is the primary outcome. A meaningful improvement can carry the decision when the interval, or a predeclared descriptive margin, supports it.
2. Authorial perspective must be preserved. Preservation can be an interval that includes zero or a predeclared bound. A significant perspective gain is not required.
3. Substantive coherence counts only where a measure has passed a validity check. The current Qwen judge has not. Sentence-final punctuation is not that measure.

Not every secondary metric has to improve. Grounding and citation behavior stay secondary and can block a promotion when they clearly worsen, without becoming the objective being optimized. No model is promoted from the current development panel alone.
