# Steering configuration, frozen before screening scores

Extractor: mean of last-token activation differences. Equation 7. The vector is not divided by its norm.

Layers, 0-based: 15 and 23. These are the paper’s middle-to-late region on a 32-layer Llama. Strengths: 0.5 and 1.0. The four candidates are `L15-a0.5`, `L15-a1.0`, `L23-a0.5`, and `L23-a1.0`.

Injection: one layer at a time. The hook adds `alpha * s` only when the layer sequence length is 1, which is the cached decode step. The prompt prefill is not modified.

The same retained title/article pairs are forwarded through the base model and through checkpoint 250. Each model gets its own direction because the adapter changes the residual stream. Checkpoint 250 is loaded read-only.

Selection, declared before scores: a candidate advances only if checkpoint-250-plus-steering minus checkpoint 250 meets the existing development rule. October style mean difference at most −0.05 and the paired interval’s high end below 0. Perspective mean not worse by more than +0.05. First-200 style interval not entirely above +0.05. Topic coverage mean not down by more than 0.05. Citation-artifact rate not up by more than 0.10. Sentence-final rate not down by more than 0.15. Source 8-gram mean count not up by more than 0.10. If more than one candidate passes, keep the smaller alpha, then the smaller layer. Do not pick the largest style movement or the best draft on each topic.

Confirmation uses that one configuration on 24 topics. If none pass, confirmation is not generated.

Generation for every arm: temperature 0.7, top-p 0.9, repetition penalty 1.15, at most 2,008 new tokens, retrieval off, one seed per topic. Prompt: `Write a blog post in the style of Jason Lemkin about: {title}`.
