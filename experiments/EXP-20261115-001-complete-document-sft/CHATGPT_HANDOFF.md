# Handoff

Checkpoint 250 remains the retained adapter. Design A was trained once and did not pass the pre-registered selection rule.

- Experiment: `experiments/EXP-20261115-001-complete-document-sft`
- Adapter: `adapter/checkpoint-164`, SHA-256 `ec35083a4b7acdcebaeb23772641049ad8ae66a3e892c7175f9bf78c01d75699`
- Retained adapter: checkpoint 250, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, unchanged
- Data: 2,624 visits, 164 steps, 2,190,077 supervised tokens. Six short X posts were omitted by the rule fixed in EXP-20261114-005.
- Style moved farther: +0.057, interval [+0.023, +0.093], n=90. Mean distance 0.625 versus 0.568.
- Task adherence and calibrated writing also have intervals entirely lower. Perspective’s pooled interval contains zero. Copy failures stay zero.
- Production ceilings are a separate table in `SELECTION.md`. They do not replace the frozen completion numbers, and their paired completion interval contains zero.
- This run also changes token count, step count, the cosine horizon, repetition, and article coverage. It does not isolate the auxiliary tasks.

Do not start Design B, social labeling, preference training, an evaluator change, or a demo integration from this result.
