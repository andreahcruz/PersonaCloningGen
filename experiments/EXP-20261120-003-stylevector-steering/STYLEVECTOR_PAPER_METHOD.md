# StyleVector method, from the local PDF

File: `docs/research/papers/[064] Zhang 2025 - Personalized Text Contrastive Activation.pdf`. The user-facing name `StyleVector.pdf` is not the filename. The paper is Zhang et al., “Personalized Text Generation with Contrastive Activation Steering,” arXiv:2503.05213v1, 7 Mar 2025. The abstract names the method StyleVector.

## What the paper does

For a user history of pairs `(x_i, y_i)`, a general model `M_g` writes a style-agnostic answer `ŷ_i = M_g(x_i)` to the same input. The style vector at one layer is the contrast between the last-token hidden state of `x_i` concatenated with the authentic answer and the last-token hidden state of `x_i` concatenated with the neutral answer.

The default extractor is the mean of those differences. Logistic regression and PCA are ablations. The paper’s main numbers use the mean difference. The mean-difference vector is not divided by its norm. The logistic-regression vector is.

Steering adds `α` times that vector to the hidden state at one layer, at every generated token after the prompt. The paper’s main position, following Rimsky et al. 2024, is generated tokens only. All input tokens and the last input token are ablations. More intervened tokens scored higher on their benchmarks. They still report the generated-token rule as the method.

They choose the layer and `α` on a validation set. The text says style is strongest from about layer 15 onward on Llama-2-7B-chat. Figure 3’s strength axis includes 0, 0.5, 1.0, and 1.5. Negative `α` moves away from the user. A large `α` disrupts generation. Their published runs use greedy decoding and 8-bit Llama-2-7B-chat. The default neutral writer is GPT-3.5-turbo. Appendix C.2 also uses Llama-2-7B itself and says the method still works.

## What this run keeps

- Same title for the authentic article and the neutral answer.
- Last-token hidden states.
- Mean difference, unnormalized.
- One layer at a time.
- Addition only on newly generated tokens.
- A predeclared pair of layers, 15 and 23 in 0-based Llama indexing, and strengths 0.5 and 1.0.

## What this run cannot copy

GPT-3.5 is not used. The neutral writer is the local base Llama 3.1 8B Instruct, which the paper allows as `M_g`. The model being steered is Llama 3.1 8B, not Llama-2-7B. Checkpoint 250 is an added arm: the same texts are forwarded through the adapter so the direction lives in that model’s activations. Pair count is a diverse train subset, not the full history. Answers are length-capped so the last token is not a length artifact. Evaluation uses the frozen October metrics, not ROUGE-L or METEOR.
