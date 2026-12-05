# StyleVector handoff

Experiment: `experiments/EXP-20261120-003-stylevector-steering`. Checkpoint 250 was not modified and was not promoted. The untouched blog test was not used. Confirmation was not generated.

1. The mechanism matches Zhang et al., arXiv:2503.05213, “Personalized Text Generation with Contrastive Activation Steering.” The local PDF filename is `[064] Zhang 2025 - Personalized Text Contrastive Activation.pdf`. The vector is the mean of last-token differences between `title + authentic article` and `title + style-neutral answer`, at one layer, added on generated tokens only. It is not normalized. The neutral writer is the local base Llama 3.1 8B, which the paper’s appendix allows, rather than GPT-3.5. Unsloth’s cached decode does not call decoder-layer hooks, so the addition is inside a copy of that decode loop. Alpha 0 reproduced Unsloth’s 8 greedy tokens. Alpha 1.0 changed them.

2. The pairs are usable for this pilot and are not a full user history. Twenty-four train-only, one-per-family articles were attempted. Twenty-one were kept after a 12-gram copy filter. Three dropped Dear SaaStr rows were copied by the base model. Mean matched length is 345.5 words, capped at 400. Five retained rows are Dear SaaStr and sixteen are conventional. A spot check showed generic prose on the same title. `blog:1779` is a looser content match because the body opens on a different question than the title. The audit was not human-approved.

3. Steering improved the base model’s October style at one setting only: layer 23, α 1.0, −0.406 [−0.662, −0.148], and the fixed-200 and fixed-400 intervals agree. Perspective did not improve. Topic coverage fell. The steered style mean, 1.404, is still well above checkpoint 250’s 0.626. The other three base settings did not improve style.

4. Steering did not improve checkpoint 250. The best style point estimate was layer 23, α 0.5, −0.027 [−0.142, +0.081]. Layer 15, α 1.0 made style worse, +0.194 [+0.079, +0.307].

5. The benefit did not extend to a clean authorial perspective. On the adapter, perspective moved closer only where drafts also became much longer and more first-person. On the base model, the style gain and the perspective distance moved in opposite directions.

6. On the adapter, fixed-200 style did not improve, and paired fixed-400 could not be estimated because fewer than five topics had both drafts long enough. On the base model, the one style gain held at 200 words (n=11) and 400 words (n=6).

7. Strong steering over-stylized checkpoint 250. Layer 15, α 1.0 added roughly 31 first-person tokens, 6.5 questions, 380 words, and a citation-artifact rate of 0.50. The same-topic opening becomes tangled rather than more precise. The base layer-23 α 1.0 opening on the CFO title also breaks into less coherent phrasing.

8. No configuration cleared the existing confirmation rule. Confirmation was not run. Thresholds were not loosened.

9. The limits are the 21-pair subset, the local neutral writer, the 400-word cap, two layers and two strengths, screening n=12, no human pair review, no writing-quality judge, and no fixed-400 estimate for the adapter. The first generated token is predicted from the unsteered prompt, which is the paper’s generated-token rule.

10. CharacterBot perspective supervision is the better next direction. TinyStyler rewrites an existing draft and does not answer the title-to-post comparison this project is running. Do not start either from this handoff. Checkpoint 250 remains the reference, retrieval off, one-line prompt.
