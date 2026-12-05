# Pair quality before training

The 12 paraphrases were frozen before this measurement. None failed the length or instruction-echo rule, so the retry was not used. October distances were not used to keep or replace a draft.

The chosen strings match `EXP-20261124-001` byte for byte, and a fresh pack reproduces the original supervised token ids. Four chosen completions are cut by the 896-token limit and those four supervised spans do not contain the end-of-sequence token. The other eight do. Decoding the supervised tokens and encoding them again matches on 4 of 12 spans. The paraphraser saw the decoded supervised span, not a hand-trimmed prefix, and the chosen article used in training was not that decode.

No separate semantic encoder is cached here. Content-word cosine is the lexical stand-in. It is not a neural semantic score. The cached Style-Embedding model is a style encoder and was not used.

## Means

| Measure | Supervised span | Original rejection | Paraphrase |
| --- | ---: | ---: | ---: |
| Words | 518.5 | 526.3 | 387.4 |
| Supervised completion tokens | 686.8 | 680.3 | 495.7 |
| Truncated at 896 | 4 | 0 | 0 |
| End-of-sequence inside the supervised span | 8 | 12 | 12 |
| Content-word recall | 1 | 0.236 | 0.389 |
| Content-word cosine | 1 | 0.183 | 0.408 |
| Digit recall | 1 | 0.358 | 0.749 |
| 8-gram Jaccard | 1 | 0.000 | 0.006 |
| October style distance | 0.738 | 1.685 | 1.355 |
| October perspective distance | 0.691 | 0.523 | 0.816 |
| Title topic coverage | 0.853 | 0.860 | 0.617 |
| Mean words per sentence | 11.7 | 14.2 | 18.0 |
| Share of sentences under 6 words | 0.276 | 0.195 | 0.110 |
| Sentence-final ending | 2 / 12 | 5 / 12 | 12 / 12 |

Content-word cosine is higher for every paraphrase than for the matching base rejection. Content-word recall is higher for 10, tied for `blog:2850`, and slightly lower for `blog:1842` (0.311 versus 0.318). Digit recall is higher wherever the span contains a number, and tied on `blog:2527`. Shared 8-grams stay near zero, so the paraphrases are not copies of the span.

The paraphrases are shorter. Every draft stopped on an end-of-sequence token before the token cap, at about three quarters of the span's word count. They were not padded back to the span length. Title coverage is lower (0.617 versus 0.860). Sentence structure moved in the intended direction: longer sentences and fewer very short sentences. All 12 paraphrases end on sentence punctuation. Only 2 of the 12 supervised spans do.

October style distance is lower for 11 of the 12 paraphrases than for the base rejections. The paraphrase is closer to the Lemkin reference profile, so the style contrast is weaker than in the original pairs. `blog:3146` is the exception (2.424 versus 1.553). Perspective distance is higher for 10 of 12 paraphrases. The original rejections were closer to the reference perspective than the authentic spans were. The paraphrases are not.

The new pairs are a stronger content match on lexical overlap and numbers. They are a weaker style contrast, a weaker title-coverage match, and a shorter completion. That is the dataset that was trained.
