# Inference control

Question: does a leading length sentence, or a 2,800-token article budget, fix length and endings without retraining?

Held fixed: the four saved families, three model identities, seed 42, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the original baselines.

Variant 1 adds one leading sentence and keeps the token cap. Variant 2 keeps the original article prompt and raises only the article cap from 1,700 to 2,800.

Writing quality is not scored. The X result is one case. No fine-tune is included.
