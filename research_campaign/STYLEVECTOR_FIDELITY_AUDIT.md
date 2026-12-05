# StyleVector fidelity audit

Screen: `experiments/EXP-20261120-003-stylevector-steering/`. Paper: Zhang et al., “Personalized Text Generation with Contrastive Activation Steering,” ACL 2025, local copy also saved as `research_campaign/papers/stylevector-2025.acl-long.353.pdf`. The screen was not rerun.

## Component verdicts

| Component | Verdict | Evidence |
|---|---|---|
| Style-agnostic response | Adapted but technically valid | The paper’s default neutral writer is GPT-3.5-turbo. Appendix C.2 also allows the base Llama. This run used the local base Llama 3.1 8B Instruct, greedy, prompt `Write a blog post about: {title}`, which does not name Lemkin. |
| Pair construction | Adapted, and the style isolation is unverified | 24 train articles, 21 retained after dropping three that shared a 12-gram with the neutral text. Both sides are cut to the shorter text and to 400 words. The paper used the full strings. A spot check shows the authentic side keeping author-specific facts, such as HappyFox headcount and ARR, while the neutral side is generic. The pairs therefore change content as well as style. There was no human review of all 21. |
| Hidden-state extraction | Faithful | Last-token hidden state of each side, then the difference. `extract.py` averages those differences and does not divide by the norm. |
| Vector computation | Faithful for the mean-difference variant | The paper’s main extractor is the unnormalized mean difference. Logistic regression and PCA were not the published default and were not used here. |
| Intervention location | Faithful for generated tokens | The paper, following Rimsky et al., adds alpha times the vector on generated tokens. `generate.py` adds it in the Unsloth decode loop after the residual, only when `q_len == 1`. Prompt tokens are not steered. |
| Hyperparameter selection | Adapted but technically valid | The paper selects layer and alpha on a validation set and says style is strongest from about layer 15 on Llama-2-7B-chat. This run predeclared layers 15 and 23 and alphas 0.5 and 1.0. It did not sweep 1.5. |
| Decoder behavior | Adapted | The paper’s published runs are greedy. This screen samples at temperature 0.7, top_p 0.9, repetition penalty 1.15, the checkpoint-250 contract. The model is Llama 3.1 8B, not Llama-2-7B-chat. Checkpoint 250 is an extra arm: the same texts are forwarded through the adapter. |

## Does the screen still stand?

The core mechanism is the unnormalized mean of last-token contrasts, added on generated tokens. That mechanism was implemented. The 21 pairs do not isolate style from content, so a failure does not show that a content-controlled StyleVector must fail. Within the tested configuration — these pairs, these two layers, these two strengths, this sampler — no checkpoint-250 candidate met the frozen rule. October style for L15 α 1.0 moved away, and that interval excluded zero. L23 α 0.5 was the closest checkpoint candidate and its style interval included zero. Confirmation was not generated.

That negative screen is valid for the configuration that was run. It is not a reproduction of the paper’s Llama-2, GPT-3.5, greedy, LaMP setup, and it is not evidence that the method cannot work under a content-matched rewrite. No repair generation was started. A repair would need new neutral texts that preserve the claims of the authentic articles, then one preregistered layer and alpha against the same unsteered control. The rejected Qwen rewrites are not that set.

## Fidelity

| Field | Value |
|---|---|
| Core mechanism implemented | Yes, for the mean-difference, generated-token rule. |
| Exact original-paper reproduction | No. |
| Adapted experiment | Yes. `EXP-20261120-003`. |
| Experimental result | Yes, for that configuration. No checkpoint-250 candidate advanced. |
| Confirmation | Not run. The development gate was not met. |
