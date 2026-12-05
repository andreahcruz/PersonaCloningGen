# Planned training runs

Recorded before the long-form runs start. The X-only run was already in progress. All three start from a new LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. None starts from pass 2 or step 735.

Shared configuration: rank 16, alpha 32, dropout 0, targets `q/k/v/o/gate/up/down`, AdamW weight decay 0.01, gradient clip 0.3, sequence limit 2,048, accumulation 4, learning rate 2e-5 cosine to 2e-6, warmup 3 percent of steps. Loss is the sum of supervised-token cross-entropy divided by the supervised-token count in the four-row group. Model seed 29877. Checkpoints at 10, 25, 50, 75, and 100 percent, plus a resume checkpoint every 200 steps. The last checkpoint is not selected automatically.

## 1. X-only specialist

| Item | Value |
|---|---|
| File | `raw/x_specialist.jsonl` |
| Rows packed | 8,640 |
| Rows dropped over 2,048 | 0 |
| Supervised tokens | 403,556 |
| Optimizer steps | 2,160 |
| Shuffle seed | 29877 |
| Started | 2026-12-03T22:56:05Z |
| Measured at step 802 | loss 2.3059, 1.499 seconds, GPU dedicated about 8.8 GiB |
| Finished | 2026-12-03T23:50:19Z, wall clock 54.2 minutes, exit 0, final loss 2.3544 |

The 8,640 rows are coverage persona and topic X rows after 1,034 DEC-049 prompt strings were removed. Remaining time at the step-802 measurement is about 34 minutes. This is one full pass, not a 40-step diagnostic.

## 2 and 3. Matched long-form pair

Both arms finished after this plan was written. They used the same ids, the same authentic outputs, and the same order.

| Item | Context-free | Context-aware |
|---|---|---|
| File | `raw/context_free.jsonl` | `raw/context_aware.jsonl` |
| Rows | 2,541 | 2,541 |
| Supervised tokens | 1,722,572 | 1,722,572 |
| Prompt tokens | 187,924 | 341,775 |
| Optimizer steps | 636 | 636 |
| System message | none | `render(optional_medium_payload)` |

Media in each arm: blog 1,087, opening 775, continuation 500, Dear SaaStr 158, Q&A 21. Twenty-nine source rows were removed from both arms because one of the two rendered sequences exceeded 2,048 tokens. The original shuffle seed for the long-form pool was 29878, applied before that shared drop.

The aware system message is the generator-context.v1 renderer. For an opening row it is the persona-guidance heading, the opening voice and format lines, and `Medium: opening.` The payload has no required facts, no retrieved evidence, and no style examples. Inference with context calls the same `render()` function. Inference without context sends the user request only.

The extra 153,851 prompt tokens are the treatment. Supervised tokens and optimizer steps match. This pair does not teach required-fact use. The separate 16-item schema benchmark puts the required amount only in `required_facts` and is not a training file.

Measured long-form rate after launch: step 1 took 5.141 seconds and step 26 took 3.995 seconds. That is under the 30-second cut. The context-free arm finished at 2026-12-04T00:43:25Z after 52.5 minutes, 636 steps, and 1,722,572 supervised tokens. The context-aware arm finished at 2026-12-04T01:30:41Z after 47.0 minutes, also 636 steps and 1,722,572 supervised tokens. Its messages matched `render(context_payload)` at startup.

LinkedIn-only and social-only files stay unlaunched. No adapter is installed.
