# Perspective-task and two-stage schedule feasibility

Neither task is launched.

## CharacterBot-style authorial perspective

The local CharacterBot PDF trains four things: next-token pretraining on essays, authorial-perspective reframes of those essays, multiple-choice opinion questions, generative opinion questions, and a style-transfer rewrite, with a shared CharLoRA matrix. The questions in the paper were written by GPT-4o and checked by people.

What we have is authentic Lemkin essays with family splits and titles. What we do not have is a human-checked set of opinion questions whose correct answer is independent of the article text. Building those questions with a model would spend an API or a local judge that has not been calibrated for this author's claims, and it would risk writing the target opinion into the prompt. CharLoRA is a different parameter layout from the checkpoint-250 LoRA and is out of scope.

A narrower perspective task is feasible only as the reverse-instruction arm: the user turn names the argument in a label, and the target remains the untouched article. That does not reproduce CharacterBot. It tests whether stating the argument, without quoting it, changes the draft. Until the instruction audit in `REVERSE_INSTRUCTION_SFT_DESIGN.md` passes, even that arm stays unlaunched.

Feasibility verdict: the paper's perspective tasks are not ready. The missing piece is a frozen, non-leaking, human-audited opinion key. CharLoRA is not the next run.

## Two-stage format-balanced SFT

Stage one would continue checkpoint 250 on train blogs only. Stage two would add a matched number of LinkedIn and X targets with distinct topic strings, under the same token budget as a blog-only control of equal length. The Llama 3 report's warning, already noted in the 2026-11-19 review, is that short-only supervised fine-tuning hurt long context. Our current loss is the other imbalance: blog tokens dominate.

The blocker is the social pool. Prior social instructions repeated one LinkedIn line and one X line, and the square-root reweight moved opening perspective away from the author (`EXP-20261113-001`). Topic labels from the social repair are not human-approved. A second stage on those lines would teach a repeated instruction, not a format.

Feasibility verdict: the schedule is definable and should not be trained until social prompts have distinct, audited topics and a blog-only control of the same step count. It is not the next experiment.
