# Independent evaluation plan

This plan is prepared and not executed. The reserved blog families, the consumed 64-title panel, and the independent social reserves were not opened. WAVE-C-74 was not started.

DEC-047 recommends one length-matched topic-preference experiment before this evaluation. That experiment is not authorized by the closeout and was not trained. If that recommendation is declined, this protocol still applies to the current route, and the social topic gap stays in the report.

## Frozen system

The pipeline file from DEC-046 was reviewed and not replaced: `experiments/EXP-20261202-003-model-tournament/PROPOSED_FINAL_PIPELINE_CONFIG.json`.

- Pass 2, `experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter`, hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Conventional blogs. Dear SaaStr, openings, and continuations stay on this adapter as a proposal with n=2, not as confirmed task support.
- DPO step 735, `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735`, hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. X and LinkedIn. Not installed.
- Direct Llama-3 chat template, `apply_chat_template` with `tokenize=True` and `add_generation_prompt=True`. One user turn. Do not use the historical closeout tokenization. It adds a second beginning-of-sequence token.
- End ids `128009` and `128001`. Do not add `128008`.
- Temperature 0.7, top-p 0.9, repetition penalty 1.15, sampling on, natural end of sequence. No character truncation.
- Total budget 4,096. Output budget is 4,096 minus the prompt tokens.
- No medium guidance, style example, dense retrieval, LightRAG, or PersonaRAG in the proposed route.
- Evaluator `completion-assessment.v2`. Do not install the reconstructed v1 over it.
- QA is unsupported. Grounded persona writing is unsupported. The base model is not a persona writer.

## What the evaluation answers

Practical performance of the routed system: finished drafts, platform length, semantic topic, style, and medium fidelity, each with its denominator.

The research comparisons, on the same reserved prompts:

- Fine-tuning versus the base instruction model, with no adapter.
- The routed adapter versus the other adapter on that medium. This tests the two-adapter route.
- Fine-tuning only versus the existing automatic dense note on the routed adapter. This is the implemented retrieval baseline. It is not the paper's PersonaRAG agent loop. It is a comparison arm, not a change to the default.

## Sample, seeds, and baselines

Draw the prompts once, under a separate instruction, and write the draw down before generating. Do not use the development confirmation titles as the independent set.

- 30 conventional blogs from the reserved families. Seeds `2987601` through `2987630`.
- 30 X posts from the independent social reserve. Seeds `2987701` through `2987730`.
- 30 LinkedIn posts from that reserve. Seeds `2987801` through `2987830`.

Each prompt is generated three times for the main comparison: base model, pass 2, and DPO step 735. The same seed is used for the three adapters on that prompt. That is 270 generations.

Ten prompts in each medium, the first ten seeds of each block, also get the automatic dense arm on the routed adapter only. That is 30 more generations. No other retrieval arm is added.

Historical results that must be cited and must not be pooled:

- The 30-topic file `data/openai_ft/lemkin_gold_eval.jsonl` is the existing comparison benchmark. It is not this untouched set.
- Model F / F-REL and the unified panels used other prompts and other scorers.
- DEC-043's five-blog comparison used a different panel and an earlier completion rule.

Report those as prior panels. Do not average them with the reserved-set table.

## Metrics and the reading

For every draft, report:

- Finished under v2, the unfinished reason, and whether the draft is inside the platform limit. X is 280 characters. LinkedIn is 3,000. Those are not the finished flag.
- Style distance on all drafts and on finished drafts, with both sample sizes. Do not rank a checkpoint on the finished-only mean when the unfinished drafts are farther.
- Semantic topic with the five codes: direct, partial, neighboring, unrelated, ambiguous. One recorded reading. Not the Qwen judge. Lexical topic hits may be shown as an exploratory column.
- Joint success: finished and inside the platform limit and direct. A second joint column may accept partial. Do not collapse the three gates into one score.
- For the dense arm, whether the draft uses the note, contradicts it, or ignores it, plus any eight-word copy window.

No unvalidated aggregate score.

A separate grounded probe stays outside the persona table. A base-model fact answer is not persona writing.

## Statistics

Pre-register one comparison per medium: the routed adapter against the base model, and the routed adapter against the other adapter. Report paired finished counts and the style means defined above. The dense arm is a third, labeled comparison on its 10 prompts. Do not add tests after seeing the reserved drafts.

## After the evaluation

Do not train, tune, or choose an architecture on these drafts and then describe the same material as untouched. If a later change is trained on them or selected because of them, say that this set is consumed and name a new independent set before any further claim.
