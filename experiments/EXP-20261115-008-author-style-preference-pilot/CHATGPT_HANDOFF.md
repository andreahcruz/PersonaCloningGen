# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Topic labeling is frozen. No training, no bulk social labels, no October 2026 change, no index rebuild, no demo edit.

`experiments/EXP-20261115-008-author-style-preference-pilot` compared 24 train-owned blogs with their publication titles against new checkpoint-250 drafts on the one-line contract. The automated checks mark 1 suitable, 14 questionable, and 9 unsuitable. Those checks are not human preferences. The pairs are confounded by length and by numbers that do not overlap. Copying of the paired article was not observed. Do not start DPO.

The recommended next training experiment, not started, is a fresh style LoRA on the non-instruct Llama 3.1 8B base using admitted train blogs with no topic line, then a merge into the instruct weights, scored with the unchanged October evaluator. Do not run that raw-text loss on the instruct checkpoint, and do not download or train anything from this handoff.

Read `TOPIC_LABELING_CLOSURE.md`, `PREFERENCE_PAIR_FEASIBILITY.md`, `STYLE_ADAPTATION_METHODS.md`, and `NEXT_EXPERIMENT_RECOMMENDATION.md`.
