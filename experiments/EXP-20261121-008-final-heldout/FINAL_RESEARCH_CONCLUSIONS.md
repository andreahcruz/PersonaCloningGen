# Final research conclusions

These 32 titles were not used to choose the adapter. Checkpoint 250 had already been selected. Nothing in this file changes the prompt, the cap, the retriever, or the adapter.

1. Checkpoint 250 is closer to the validation style profile than the base model on this held-out sample. The pooled mean difference is −1.098, and the interval is −1.254 to −0.944.
2. The style difference remains on the first 200 words (−0.858, interval excludes zero, 27 pairs) and on the first 400 words where both drafts are long enough (−0.667, 13 pairs, interval excludes zero).
3. Authorial-perspective distance is closer in the pool (−0.156, interval excludes zero) and on conventional titles. The Dear SaaStr perspective interval includes zero. Perspective distance is a feature distance. It does not verify that a claim is the author’s opinion.
4. Topic coverage is slightly lower for checkpoint 250 (pooled −0.061). The interval includes zero in the pool and in both strata. That is not a demonstrated coverage trade-off under the existing interval.
5. All 32 base drafts and 31 checkpoint drafts stopped on an end-of-sequence token. One Dear SaaStr checkpoint draft used the full 2,008 tokens. Mean length is 600 tokens for the base model and 706 for checkpoint 250. The pooled length interval includes zero. The extra length is concentrated in conventional titles.
6. The style result is present in both Dear SaaStr and conventional writing. Perspective and length are not the same in the two strata. Sentence-final counts are 16 of 32 for the base model and 18 of 32 for checkpoint 250. The paired interval includes zero.
7. Intervals exclude zero for style on the full draft, the first 200 words, and the eligible first 400 words, in the pool and in each stratum that has enough pairs. They exclude zero for pooled and conventional perspective, for pooled and Dear SaaStr lexical overlap, and for conventional token length. They include zero for topic coverage, repetition, sentence-final rate, citation artifacts, Dear SaaStr perspective, and pooled length.
8. The evaluators do not rate logical consistency, factual support, or whether a first-person story is the author’s. Lexical overlap can rise while an argument still drifts. Citation counts record URL and Twitter-image strings. They do not audit the claims. No person rated these 64 drafts.

The result that this test can support is the style comparison, including the matched openings. It does not license a new decoding cap or another adapter.
