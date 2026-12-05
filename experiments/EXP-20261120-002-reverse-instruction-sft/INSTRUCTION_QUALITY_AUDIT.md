# Instruction quality audit

Status: automated and locally inspected. Not human-approved.

Eligible articles: 1,829. Retained: 1,829 (100%). Dropped: 0.

Strata retained: 1,564 conventional, 265 Dear SaaStr. That is the admitted train mix, not a new sample.

Argument shapes, from the title rule: 1,185 claim, 431 question, 102 why, 64 how-to, 47 comparison. A contrast flag was added on 1,742 articles. The flag is common because a single contrast word anywhere in the article turns it on. It does not name the tradeoff.

Four instruction strings occur twice. Each pair is an admitted train pair with the same title and the same source family, and a different body hash: `blog:1391`/`blog:1793`, `blog:2172`/`blog:2912`, `blog:2784`/`blog:2904`, `blog:2901`/`blog:2931`. The builder did not collapse different titles. Both copies stay in both arms because they were already in the eligible set.

A stratified sample of 30 instructions, 15 Dear SaaStr and 15 conventional, is in `raw/instruction_sample.jsonl`. Local reading of that sample: each row is a writing instruction, the audience is a closed label, the argument repeats the title inside a task frame, and the structure line is one of the closed sentences. None of the sampled rows is a shortened article. None names a company, number, or event that is not already in the title.

## Gate

The builder does not systematically misstate arguments or invent author opinions. It retains the full diverse title population. The limitation is recorded above: the argument is not a body thesis. That limitation is not the stop condition. Training is allowed to start.

Supervised target tokens, counted with the canonical chat contract, are 2,242,959 in each arm. Control prompt tokens are 124,542. Treatment prompt tokens are 242,169. The extra instruction tokens are the only token difference.
