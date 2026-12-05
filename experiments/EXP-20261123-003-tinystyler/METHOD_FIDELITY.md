# TinyStyler fidelity

Source: `docs/research/papers/[082] Horvitz 2024 - TinyStyler Few-Shot Style Transfer.pdf`. Code is named at `https://github.com/zacharyhorvitz/TinyStyler`. This run does not execute that repository.

## What the paper does

Section 3.1 paraphrases a text with `tuner007/pegasus_paraphrase`, embeds it with `AnnaWegmann/Style-Embedding`, and trains `google/t5-v1_1-large` to reconstruct the original text. The STYLE vector is projected from 768 dimensions onto the T5 hidden size and prepended to the input embeddings. Appendix A.1 samples paraphrases with top-p 0.80, temperature 1.5, and beam size 8. Training uses learning rate `1e-5`, batch 16, accumulation 4, Adam, weight decay 0.01, a constant schedule, 2,000 warmup steps, and 230,000 steps.

Section 3.2 transfers style by paraphrasing a source and reconstructing it under the mean-pooled STYLE embedding of target examples. Section 3.3 self-distills on filtered synthetic pairs so inference no longer needs the paraphraser.

The paper’s training corpus is the Reddit Million User Dataset, 10 comments per user, at most 60 PEGASUS tokens. This project does not have that corpus.

## Checkpoint dimensions

`google/t5-v1_1-large` has `d_model` 1024. The paper text says 512 in the body and 412 in Appendix A.1.3. The named checkpoint decides the projection: 768 to 1024. STYLE pooling is mean pooling over tokens, with no extra normalization module.

## What this run is

This is not an exact reproduction. It does not train for 230,000 steps on Reddit. It tests whether the published paraphraser and STYLE encoder can be loaded, and whether PEGASUS paraphrases of train-only Lemkin passages preserve meaning. Reconstruction training starts only after that audit passes.

EDITORS neutral statements are not TinyStyler pairs. The local 8B extractor is not reused.
