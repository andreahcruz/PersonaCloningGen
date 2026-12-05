# Style-first panel handoff

Experiment: `experiments/EXP-20261120-001-style-first-panel`. Date: 2026-11-20. Checkpoint 250 stays. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training. No adapter promotion. The unused 16+16 blog test was not spent. The 30-topic gold file was not a generation input.

Read `metrics/PROTOCOL.md` before quoting a JSON metric. The registered generation contrast is `metrics/development_contrasts.json`. The calibration narrative is `EVALUATION_CALIBRATION.md`. `metrics/calibration.json` is a discarded alternate.

## Answers

1. Unexplored, with the local PDF read: CharacterBot (perspective reframing, opinion questions, style transfer, CharLoRA), TinyStyler, StyleVector activation steering, RAGs to Style (Wegmann retrieval plus generator fine-tune), and the Jangra and Wang evaluation protocols. Absent from the local library, so unread and unimplemented: Panza, PerFine, GLASS, and EDITORS. StyleAdaptedLM has a confounded neighbor in `EXP-20261116-001`, not a clean negative. Detail: `LITERATURE_METHOD_MATRIX.md`.

2. No simple style intervention improved checkpoint 250 on this panel. Compact persona (B) and flexible format (C) were inconclusive and slightly worse on the October point estimate. Style-habit prompting (D) moved October style away, and the interval excluded zero (+0.101 [+0.026, +0.173]). One-step revision (F) also moved it away (+0.768 [+0.042, +1.840]), mostly because two revisions became short and off the title while four came back unchanged. Exemplar prompting (E) was not generated. The one-line prompt remains the measured default.

3. The complementary evaluation disagrees with October style on held-out text, not on a winning prompt. Sentence order is invisible to October style and visible to local coherence. Topic swap is invisible to October style and visible to title Jaccard. Saved checkpoint-250 drafts can beat authentic articles on full-draft October distance while losing on topic overlap and local coherence, and the first 200 words do not show that draft advantage. On the new prompt panel there was no October win for another component to overturn. D and F were October losses; the first 200 words agreed.

4. The next fine-tune to design, and not to launch from this handoff, is the reverse-instruction ablation in `REVERSE_INSTRUCTION_SFT_DESIGN.md`: the same train-only articles, title-only control versus a frozen instruction that names topic, argument, audience, and structure, without quoting the target. Do not launch CharLoRA, DPO, another epoch, another seed, or another StyleAdaptedLM merge. CharacterBot perspective questions are not feasible until a human-audited opinion key exists. A two-stage format balance waits on distinct, audited social prompts. See `PERSPECTIVE_FEASIBILITY.md`.

5. Implemented and not jointly validated with checkpoint 250: the persona JSON, a format specification, dense retrieval, and LightRAG F-SOURCE. Dense retrieval with this adapter was already measured separately and moved style away. Official Model F is F-REL on a different adapter. The Ollama `generate.py` path is not this system. See `ARCHITECTURE_INTEGRATION_AUDIT.md`.

6. Default inference: checkpoint 250, retrieval off, `Write a blog post in the style of Jason Lemkin about: {title}`, temperature 0.7, top_p 0.9, repetition penalty 1.15. Optional factual mode, from earlier measured runs and not from this panel: the train-only dense index, reported as its own mode because it spends style. Persona, flexible format, habit lines, and revision are not optional upgrades after this panel.

## Ranked next step

1. Keep the default above. Do not promote B, C, D, or F.
2. If a training run is authorized later, build the reverse-instruction pair under the design-doc audit. The prepare.py `reverse_ready` flag is a different constructor and does not clear that audit.
3. Leave CharacterBot, TinyStyler, StyleVector, and RAGs to Style unimplemented until a run is designed against the local PDF rather than a title.
4. Do not spend the frozen blog test to re-check this null prompt result.

## What the files are

| File | Role |
| --- | --- |
| `LITERATURE_METHOD_MATRIX.md` | Paper-backed method classes |
| `ARCHITECTURE_INTEGRATION_AUDIT.md` | What actually ran together |
| `EVALUATION_CALIBRATION.md` | Complementary metrics versus October style |
| `STYLE_INTERVENTION_COMPARISON.md` | The 40 development drafts |
| `REVERSE_INSTRUCTION_SFT_DESIGN.md` | Designed, not launched |
| `PERSPECTIVE_FEASIBILITY.md` | Perspective tasks and the two-stage schedule |
| `raw/generations.jsonl` | The 40 drafts |
| `metrics/development_contrasts.json` | Registered contrasts and the failed gate |
| `metrics/development_summary.json` | Second scorer; same October means, same decision |
| `metrics/confirm_plan.json` | `run: false` |
