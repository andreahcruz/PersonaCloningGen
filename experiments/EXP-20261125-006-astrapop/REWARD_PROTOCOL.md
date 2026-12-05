# Reward protocol, written before policy optimization

This is an adapted ASTRAPOP reward, not the failed unpenalized Wegmann cosine in `EXP-20261125-004`.

The paper's individual-author reward is LUAR cosine. LUAR is not local. This pilot uses the local Wegmann STYLE encoder in the same role: one vector for the target author and cosine similarity as `SIMsty`. The source vector is the neutral paraphrase, and the target vector is the mean of five other train-only Lemkin excerpts. The target passage is not one of those excerpts.

The paper's total reward, with alpha 0.5, is

`R = SIMsty(output, target) + (1 - SIMsty(output, source)) - (LP^0.5 - 1)`

`LP = exp(1 - min(source_tokens, output_tokens) / max(source_tokens, output_tokens))`

Token counts use the pinned Llama tokenizer. An empty output receives reward -1000. Policy optimization starts only if, on the calibration set, the mean reward of complete authentic sentences is higher than the mean reward of three-word fragments and higher than punctuation-only strings.

The first calibration used the full formula. Mean rewards were authentic 0.613, three-word fragment 1.129, punctuation 0.860, and the word "really" repeated 1.307. The away term rewards any text that is unlike the paraphrase, including fragments and punctuation. No policy update used that formula.

Appendix A.3 of the paper reports that, on the community task, the away term did not help and toward plus the length penalty was the best reward for each policy algorithm. The second calibration therefore uses only

`R = SIMsty(output, target) - (LP^0.5 - 1)`

with the same empty-output floor. Policy optimization starts only if this second calibration ranks complete authentic sentences above fragments, punctuation, and the repeated catchphrase.
