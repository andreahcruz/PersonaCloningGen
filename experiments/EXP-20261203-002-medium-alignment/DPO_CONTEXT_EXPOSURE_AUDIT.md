# DPO context exposure

A row is counted as context-conditioned when its stored prompt contains a style example, medium-guidance sentence, retrieved note, supplied-figure instruction, persona profile, graph or catalog note, distractor, missing-evidence instruction, or a previous-section continuation. The reference policy is the checkpoint named in the training script. These JSONL rows do not store a separate reference-model path.

Adapter hashes. Pass 2 unchanged: True. Step 735 unchanged: True.

- dpo_authentic_base: 12 pairs, 0 context-marker prompts (0.000). EXP-20261124 authentic DPO, base-model reference arm.
- dpo_authentic_cp250: 12 pairs, 0 context-marker prompts (0.000). EXP-20261124 authentic DPO, checkpoint-250 reference arm.
- dpo_content_matched: 12 pairs, 0 context-marker prompts (0.000). EXP-20261126 content-matched DPO.
- dpo_full_blog: 1577 pairs, 0 context-marker prompts (0.000). EXP-20261127 full-blog DPO.
- dpo_multitask_pass2: 4000 pairs, 600 context-marker prompts (0.150). Pairs for the multitask DPO run whose step 8000 adapter is pass 2.
- dpo_scale_128: 128 pairs, 0 context-marker prompts (0.000). EXP-20261127 128-pair scale run.
- dpo_579: 580 pairs, 40 context-marker prompts (0.069). Beta 0.1, learning rate 5e-7, started from coverage step 3632. Reference log-probabilities were computed on that start checkpoint before the update.
- dpo_735: 740 pairs, 44 context-marker prompts (0.059). Beta 0.1, learning rate 5e-7, started from interleaved step 3632. Reference log-probabilities were computed on that start checkpoint.
- dpo_114: 114 pairs, 0 context-marker prompts (0.000). Beta 0.1, learning rate 2e-7, started from a copy of step 735. The frozen reference is step 735. The original step 735 directory was not the write target.

## Step 735

The constructed file contains 740 rows and 44 prompts with an evidence, guidance, style, or continuation marker. Kind counts are {"persona": 311, "topic": 380, "realization": 40, "guided": 5, "style": 4}. Topic rows put a taxonomy label in the about-slot and do not attach retrieved evidence. The trained update packed 735 of these pairs. It did not continue the coverage curriculum's system-message guidance, style examples, or dense notes as a main objective.

The JSONL has 740 constructed pairs. The training log in EXP-20261202-002 RESULTS.md records 735 packed pairs; pairs over the 2,048-token limit were not trained. Of the constructed rows, prompt_has_supplied_figures is {"False": 700, "True": 40} and kind counts are {"persona": 311, "topic": 380, "realization": 40, "guided": 5, "style": 4}.

Marker counts: {"required_facts": 40, "style_example": 4}.

Medium counts: {"blog": 320, "x": 200, "linkedin": 180, "opening": 40}.

Corruption or category counts: {"blog_unfinished": 120, "x_overlong": 120, "blog_repetitive": 80, "blog_topic_drift": 80, "x_topic_drift": 80, "linkedin_unfinished": 60, "linkedin_overlong": 60, "linkedin_topic_drift": 60, "opening_unfinished": 40, "figures_changed": 40}.
