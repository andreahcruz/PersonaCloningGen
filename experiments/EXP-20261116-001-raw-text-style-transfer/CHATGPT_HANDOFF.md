# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Do not start another experiment from this result.

`experiments/EXP-20261116-001-raw-text-style-transfer` trained one rank-16 QLoRA on local `meta-llama/Llama-3.1-8B` revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, using 1,637 admitted train blog bodies and end-of-text token 128001. The reported adapter is `0c441f6933b65a7397e0877c31513872ba389cb0854cd70eaf4803a8c9ec846f`. It is applied to the pinned NF4 instruct model. It is not merged into the weights and it is not combined with checkpoint 250.

On the unchanged October 2026 panel, retrieval off, style distance versus checkpoint 250 moved the wrong way: +0.368, interval [+0.318, +0.416], on blogs, LinkedIn, and X. The first-100-word diagnostic moved the same way. Task adherence was slightly higher and copy failures stayed at zero. The transferred model was not reliably closer to the author than the unmodified instruct model.

This is not a controlled raw-text-versus-instruction-loss test. A negative result does not show that raw-text adaptation cannot work, and it does not authorize a social-text expansion. Read `notes.md`.
