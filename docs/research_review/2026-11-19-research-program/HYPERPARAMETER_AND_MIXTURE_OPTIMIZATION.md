# Hyperparameter and mixture optimization

Assumption: the checkpoint-250 worker's mask and token-mean reduction are correct (`EXP-20261111-010` `worker.py`). The configuration is still a single point: r=16, α=32, dropout 0, 1e-4, cosine, warmup 0.03, clip 0.3, 250 steps, 96.4% blog tokens, title-only blog prompts, generic social prompts.

Hardware is an RTX 5070 Ti 16 GB. Long articles already push host RAM to the floor (`EXP-20261118-001` reached 181 MiB). A grid that reloads 8B for every cell will be dominated by restarts, not by information.

## What not to search

Do not run a factorial of rank × learning rate × epoch × mixture. Rank was not the lever in QLoRA's Alpaca table once all seven projections were adapted, and every Lemkin run already uses those projections. Epochs past one fresh pass did not clear the style bar and moved citations (`EXP-20261118-002`). Another 250-step replay at 1e-4 on the same titles repeats `EXP-20261118-001`.

Bayesian optimization on this machine is a poor fit. Each observation is a multi-hour, RAM-fragile job, and the style noise at n=32 is larger than the differences a tuner would chase. Successive halving on a cheap endpoint is the method that matches the budget: kill a cell when a development guard fails, spend the second seed only on a survivor.

## Order of levers

The order is by the chance of changing a decision, given the negatives already in hand.

1. **Conditioning of the target.** Title-only reconstruction is untested as a contrast. Liu et al. name-masking is the literature version. An extractive brief is the project version. One of them, not both.
2. **Pipeline, not weights.** Dense retrieval already changes style by +0.13 on checkpoint 250. Crossing the other adapters is cheaper than a new train and can reverse a factual-mode ranking. See `ADAPTER_PIPELINE_INTERACTION_PLAN.md`.
3. **EchoSign article holdout.** Specified, not run. Tests one memorized prior.
4. **Loss balance.** Square-root on the full mix failed. A social-only adapter is a different hypothesis and waits on topic audit. Do not retune LinkedIn visit counts inside token-mean blog windows.
5. **Learning rate, only on a continuation from checkpoint 250.** Use 1e-5 for a 60-step continuation so the run cannot be mistaken for a fresh 1e-4 retrain. Both the treatment and the title-only control use 1e-5. Learning rate is then not the intervention.
6. **Rank 32 or 64.** One cell, only if a conditioning change wins on invention and loses on style in a way that looks like under-capacity. CharacterBot used rank 64 on a different setup. That is not a reason to start there.
7. **Dataset order.** `EXP-20261114-003` already failed as a replacement. Leave it.

## Mixture rules if a mixture cell is ever reopened

- Report visits and supervised-token shares. They are different. Checkpoint 250 is 1,000 social visits and 3.6% social tokens.
- Dear SaaStr is 159,319 of the complete-article tokens in the train-only census, against 2,083,640 conventional (`EXP-20261118-001`). A "more Q&A" cell has to increase that share on purpose. The current file does not.
- Openings supervise an interior end-of-turn. Any cell that increases opening share has to watch early EOS. The square-root run already showed that movement.
- One change per cell: either drop continuations, or change the prompt, or change the loss weights.

## Format strategy

Keep one blog adapter until a conditioning run beats it under the non-inferiority rule. Do not average X compliance into that decision. X under checkpoint 250 often exceeds a single-post shape (`EXP-20261118-003`: the 80-word format rule passed for 3 and 5 of 16). A format specialist is justified for X if the pipeline pilot shows the blog adapter still misses the cap when the prompt is a real distinct topic. That specialist is a later cell, with example-level loss and no articles in the batch.

## Selection goals, not one score

| Goal | Cell allowed to win it |
| --- | --- |
| Blog style and completion | Blog adapter or conditioning continuation |
| LinkedIn without stock openings | The EchoSign holdout or a social adapter, not another blog epoch |
| X length compliance | Decode constraint or a social adapter |
| Factual support | Retrieval mode, possibly different weights |
| Copy and fabricated links | A guardrail on every cell. A style win with a citation-rate increase loses |
| Latency and RAM | A cell that needs a second full 16k epoch loses to a 60-step continuation if both pass the same bar |

Validation on the 32 prompts may stop a cell. It may not redefine the hypothesis. The test file is one shot, blog only, after the development gate.
