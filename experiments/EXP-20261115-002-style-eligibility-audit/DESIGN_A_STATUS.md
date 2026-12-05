# Design A status

Read on 2026-11-15 from the registered run `experiments/EXP-20261115-001-complete-document-sft`. This audit did not launch, resume, stop, or edit that run. It did not start a generation or a judge. `october-2026.v1` was not changed. No evaluator metric was added.

## Training

`metrics/completion.json` records supervisor status `COMPLETED`, return code 0, training status `PASS`, global step 164, and no error. `raw/launch_status.json` records the same completion, elapsed 2,975.5 seconds. `metrics/training.json` records status `PASS`, 164 optimizer steps, 2,624 examples, and 2,190,077 supervised tokens. That token total matches the preflight in `metrics/preflight_dataset.json`. The visit mix in the step log is 1,630 blog, 300 LinkedIn, and 694 X. Every logged gradient was finite. Loss reduction is `token_mean`. Train time in that file is 2,902.3 seconds.

`metrics/progress.json` and `raw/progress_heartbeat.json` still say `RUNNING` and `worker: alive` at step 164. Those two files were not rewritten after the supervisor exit. The completion record and `training.json` are the terminal status. Nothing in this audit restarted the process to “finish” the heartbeat.

Validation loss, token mean:

| Step | Loss |
|---:|---:|
| 0 | 3.5885543823242188 |
| 41 | 2.863964557647705 |
| 82 | 2.7676026821136475 |
| 123 | 2.738642692565918 |
| 164 | 2.7323246002197266 |

The minimum available RAM recorded in `completion.json` is 190,283,776 bytes. Peak GPU use is 11,281 MiB, and the minimum GPU headroom is 5,022 MiB. The run still returned 0. That RAM figure is a host-pressure warning for any later load. It is not a reason to rerun these 164 steps.

## Adapter identity

Final checkpoint: `adapter/checkpoint-164`.

SHA-256 recorded for that adapter and for `best_checkpoint`: `ec35083a4b7acdcebaeb23772641049ad8ae66a3e892c7175f9bf78c01d75699`.

`training.json` marks checkpoints 41, 82, 123, and 164 `PASS` and `verified: true`. Each reloaded loss equals the saved eval loss. The selected adapter field says “final step, not lowest validation loss.” Step 164 is also the lowest of the five recorded eval losses. Selection by loss was not the rule, and this audit does not promote the adapter.

Checkpoint 250 stays the retained adapter until a scored comparison accepts a replacement. Its SHA-256 is unchanged: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

The six omitted X posts remain the preflight list `x:14086`, `x:17166`, `x:12367`, `x:16142`, `x:18240`, and `x:19810`.

## Evaluation outputs

`raw/frozen_generations.jsonl` contains 15 rows, all `arm: design_a`, all `budget: october_frozen`. The mix at the time of this read is 4 blog, 4 LinkedIn, 4 X, and 3 talk. Stop reasons are mixed `eos` and `length`. There is no judge file, no score file, and no production-ceiling generation file (2,008 / 551 / 91) in the run directory.

Those 15 rows are not the comparison. The pre-registered rule in `config/selection_policy.json` adopts Design A only when paired style distance moves closer to the author and the 95 percent cluster-bootstrap interval excludes zero in that direction, with perspective, task adherence, writing quality, completion, copying, and format as guardrails. An interval that contains zero leaves checkpoint 250 in place. Validation loss is recorded and is not the selection metric. That comparison has not been scored.

No new GPU evaluation was started.

## How a later comparison should be read

The written selection policy already puts author style first and treats the other scores as guardrails. A later read should keep that order and add perspective beside style as the behavior we are trying to gain: the draft should sound like the author and hold his stance.

Topic adherence, writing quality, completion, copying, and practical generation behavior stay safeguards. They can reject an adapter. They are not the reason to prefer it. Exact generation-length matching is not a fine-tuning objective. Format-aware prompting and the application check can carry output length. Format-specific length and completion stay in the report as diagnostics, at the frozen October budgets and, separately, at 2,008 / 551 / 91. The existing fixed-length style diagnostic stays so the comparison with checkpoint 250 is matched. No new style metric is added, and `october-2026.v1` stays the judge.
