# EDITORS fidelity

Source: `research_campaign/papers/editors-2611.20846.pdf`. This experiment follows the style-imitation path, not authorship attribution.

## What the paper does

Section 3.2 trains a diagnostic LoRA from zero on style-neutral statements with next-token prediction. Those statements are extracted by the Appendix G.1 prompt. The content adapter is discarded after diagnosis.

Appendix D recovers the input subspace without forming the dense update. For `ΔW = B A`, it takes an orthonormal basis `Q_B` of the column space of `Bᵀ`, forms `A_eff = Q_Bᵀ A`, and takes the leading right-singular vectors of `A_eff` as `V`. The main configuration uses query, key, and value projections, rank 8, alpha 16, and dropout 0.1. The reported style-imitation sweep prefers the largest tested `k`. With rank 8, `k = 8` is the full diagnosed subspace. The figure that uses `k = 16` trains a rank-16 diagnostic adapter. This run uses rank 8 and `k = 8`.

Section 3.3 defines `P⊥ = I − V Vᵀ` and applies it to the whole module input:

`h = (W + ΔW_style) P⊥ x`

The frozen weights and the style LoRA both see the deflated input. A penalty that makes the style weights orthogonal to the content weights is the comparison the paper rejects.

Section 3.4 initializes the style-imitation adapter at zero. It does not copy the authorship-attribution warm-up adapter. Training is author-conditioned language modeling on the original passages. Inference keeps the frozen base, `P⊥`, and the style adapter. The diagnostic adapter is not part of the deployed model.

Appendix F loads models in NF4 with bfloat16 and uses a 1,000-token maximum. The diagnostic stage runs for two epochs. The default style-imitation stage skips warm-up and trains for eight epochs. Learning rate is `2e-4`, warmup ratio 0.05, weight decay 0.01.

## Adaptations recorded before training

The extractor is the pinned local Llama 3.1 8B Instruct 4-bit model. The paper uses GPT-4o mini. The first extraction used the first 700 words. Two later audit-only repairs are recorded in `NEUTRAL_DATA_AUDIT.md`: an added number-and-JSON constraint, then a 250-word passage cap after the 700-word outputs were truncated. The author string would be Jason Lemkin if style-adapter training started. The development comparison would still use the frozen title prompt and the October metrics. Checkpoint 250 is a reference arm, not the initialization of the style adapter.

Training did not start. The neutral-statement audit failed, so no diagnostic adapter and no style adapter were fit.

## Closed results that this run does not repeat

`EXP-20261122-008` is a model-adapted StyleAdaptedLM negative result: a base-model LoRA with a style identifier, applied to the instruction model. It is not EDITORS. `EXP-20261123-001` showed that naming the identifier at inference does not repair that result. `EXP-20261122-007` is a negative title-derived planning result. It is not a negative reproduction of LOGIC, LongForm, or Panza. The 24 confirmation topics stay unused. The 32-topic test stays closed.
