# Targeted completion protocol

This run was specified and not executed. The gate in `DECLARED_BEFORE_JUDGMENT.json` required the automatic judge to pass at least five of seven diagnostic checks, and then at least three more genuinely unfinished development drafts for the original DPO adapter than for checkpoint 250. The judge passed four of seven. It called an authentic train-article ending unresolved. The original adapter was three judgments higher than checkpoint 250, and that difference was not treated as evidence.

## What would have been trained

If the gate had passed, the initial policy and the frozen reference would have been the original DPO adapter, directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. That hash was verified unchanged at the start and end of the direct-DPO run. The weights would not have been edited in place. Beta 0.1, AdamW at 5e-6, at most 24 steps, dropout 0, sequence-summed chunked DPO, ceiling equal to the longest pair that preserves both endings.

Twelve pairs were specified and not built:

- Six premature-stop pairs. The chosen text is a complete admitted train article. The rejected text is an exact token prefix cut either mid-sentence or before the argument resolves, with the end-of-turn token supervised at the cut. Three of each subtype. A short legitimate ending would not have been a rejected example.
- Six appropriate-stop pairs. The chosen text is the natural article, including an unconventional ending when the source has one. The rejected text is that article plus a redundant continuation and a supervised end-of-turn token. Useful extra content would not have been the rejection.

Source families would have been admitted train blogs outside the diagnostic families `blog:1`, `blog:8`, `blog:9`, and `blog:10` where practical, and outside the development titles. Shuffled paragraphs, planted contradictions, and general incoherence pairs were excluded from this run even if the gate had passed.

The preservation criteria, also written before any new drafts, were three fewer unfinished drafts than the original adapter, no rise of three or more in excessive continuation or incoherence, and mean style and perspective no more than 0.05 worse than the original adapter. Meeting them would not have authorized promotion.

No second repair run is queued. The pair file was not written.
