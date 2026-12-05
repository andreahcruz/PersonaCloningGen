# Final research findings

Experiment EXP-20261203-001. The proposed route is not installed. Pass 2 remains the operational writer. Hashes checked at closeout: pass 2 `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, step 735 `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`.

Confirmatory tests are the six preregistered joint-success comparisons: routed versus base, and routed versus the other adapter, on each medium. The routed writer is pass 2 for blogs and step 735 for X and LinkedIn. The threshold is a two-sided exact test on discordant pairs, with Bonferroni 0.05/6 = 0.0083. Other tests are exploratory. A nonsignificant result is not equivalence.

## A. Persona representation

Claim: the base instruction model names the requested social topic and does not produce a usable persona post. Evidence: base X is direct on 28/30 and jointly successful on 0/30, because every draft exceeds 280 characters. Base LinkedIn is direct on 29/30 and jointly successful on 3/30. Base blog style distance is 2.016, against 0.638 for pass 2. Experiment: EXP-20261203-001 arm A. Interpretation: topic words and a persona voice are different outcomes. Limitation: the topic codes are one agent-assisted reading. Figure: `figures/independent_model_by_medium.svg`.

## B. Fine-tuning and preference optimization

Claim: both adapters move blog style close to the train profile, and step 735 is the X writer on the independent panel. Evidence: blog all-draft style is 2.016 base, 0.638 pass 2, 0.682 step 735. The paired base-minus-pass-2 difference is 1.38, bootstrap interval 1.18 to 1.53. X joint success is 0/30, 7/30, and 23/30. The step 735 versus pass 2 X table is 17 requests only step 735, 1 only pass 2, 6 both, 6 neither. Unadjusted exact p = 0.000145, and it meets the Bonferroni threshold. Experiment: EXP-20261203-001 arms A–C, with the training history in EXP-20261202-002. Interpretation: preference optimization changed length and topic behavior on X, not only style. Limitation: one draft per request. Figure: `figures/independent_x_contingency.svg`.

## C. Training curriculum and scheduling

Claim: the interleaved schedule and the later DPO step are a different lineage from the coverage schedule and from DPO step 579. Evidence: `MODEL_LINEAGE_GRAPH.json`. Step 735’s parent is interleaved step 3632, not the second epoch and not DPO 579. The rejected 114-pair step 86 is a child of step 735 and was not accepted, DEC-048. Interpretation: historical curriculum charts are development evidence. They are not independent writing scores. Figures: `figures/model_lineage.svg`, `figures/schedule_comparison.svg`, `figures/training_rows.svg`, `figures/supervised_tokens.svg`.

## D. Medium-specific model behavior

Claim: no single adapter is strongest on every measured outcome. Evidence: pass 2 has the closest blog style. Step 735 has X joint success 23/30 against 13/30 and 0/30, and LinkedIn joint success 17/30 against 10/30 and 3/30. The LinkedIn contrast with pass 2 has exact p = 0.118 and does not meet Bonferroni. Blog joint success is 14/30 base, 13/30 pass 2, 19/30 step 735. Pass 2 versus base on blog joint success has p = 1.0. Step 735 versus pass 2 on blog joint success has p = 0.180. Interpretation: the frozen route matches the strongest confirmatory result, which is X, and the blog style result. It is not a claim that pass 2 wins blog joint success or that step 735 wins LinkedIn style. The route was not changed. Table: `INDEPENDENT_MODEL_COMPARISON.md`.

## E. Retrieval architecture interactions

Claim: on this sample, adding the registered context components does not raise joint success enough to justify the stack, and LightRAG cannot be evaluated on blogs. Evidence: 45 cells missing because the frozen note was absent, including all 10 architecture-subset blogs for LightRAG. On shared requests, dense versus no-context joint tests are all p ≥ 0.125. The stack versus step 735 is p = 0.5 on X (n=8) and p = 1.0 on LinkedIn (n=9). Experiment: EXP-20261203-001 arms D–L. Interpretation: this is an availability and a small-n result. It does not say retrieval is ineffective for every task. Grounded figure writing was already unsupported in development. Limitation: context use was not coded draft by draft beyond an eight-word overlap, which hit 4 drafts. Figures: `figures/retrieval_availability.svg`, `figures/dense_interaction.svg`.

## F. Independent generalization

Claim: the independent X panel is a milder topic demand than the development confirmation, and step 735’s length behavior carries over. Evidence: development confirmation 4/10 direct and 4/10 joint, with 10/10 finished and inside 280. Independent 25/30 direct, 23/30 joint, 26/30 finished, 30/30 inside 280. Independent prompts are taxonomy labels. Confirmation prompts were specific angles. Experiment: EXP-20261203-001 compared with DEC-047. Interpretation: the higher direct rate is compatible with easier prompts. It is not a license to train again, and the panels are not pooled. Figure: `figures/development_vs_independent.svg`.

## G. System limitations

Claim: the system still has no supported grounded mode, no complete LightRAG blog path, and no human topic rating. Evidence: DEC-046 and DEC-047 for grounded writing; the 10/10 blog catalog misses here; 495/495 topic and quality rows are agent-assisted, and perspective is indeterminate on every row because a draft-level author-evidence match was not made. A blinded packet for a later human reading is in `metrics/blinded_review/`. Interpretation: qualitative coverage is complete as an agent-assisted pass and incomplete as a human rating. No confirmatory perspective rate is reported.

## Confirmatory versus exploratory

Confirmatory and meeting the threshold: step 735 beats base on X joint success, and step 735 beats pass 2 on X joint success. Step 735 also beats base on LinkedIn joint success.

Confirmatory and not meeting the threshold: blog pass 2 versus base, blog step 735 versus pass 2, and LinkedIn step 735 versus pass 2.

Exploratory: style intervals, architecture arms, dense interactions, and the development-versus-independent prompt comparison.

Development-only: the choice of step 735 over step 86, the four-prompt and ten-prompt screens, and every result that used the confirmation or Panel B prompts.
