# Style versus grounding

Style, perspective, unsupported specifics, and copying are separate. A drop in one is not a gain in another.

## Style and perspective

Without retrieval, the three adapters are close. Checkpoint 250’s confirmation means are 0.723 style and 0.552 perspective. The other two adapters’ style gaps include zero.

Dense retrieval moves all three the wrong way on both features. For checkpoint 250 the paired changes are style +0.446 [+0.072, +0.887] and perspective +0.324 [+0.125, +0.616]. Fixed-length style does not tell the same story for every arm: checkpoint 250’s fixed-200 mean goes from 0.879 off to 0.846 dense, while full-draft style gets worse. Length is part of the full-draft movement. Dense drafts are about 200 words shorter (checkpoint 250 −204 words, interval [−368, −32]).

The style excerpts, which share no 12-gram with the outputs, still worsen perspective for checkpoint 250 (+0.242, [+0.059, +0.482]) and do not improve full-draft style. Putting author text in the prompt is not enough to hold the October profile, and the excerpt prompt is not the same instruction as retrieval-off.

## Grounding, as this diagnostic defines it

Unsupported means the surface string is absent from the prompt and from the condition’s notes. It does not mean the statement was shown to be false.

On confirmation, checkpoint 250 averages 3.6 unsupported money strings with retrieval off and 4.3 with dense retrieval. The paired money difference includes zero for every arm. Name-span means move around, and the checkpoint-250 paired change includes zero. The detector flags title-case headings, so a name-span mean is not a count of invented people. URL-bearing drafts become rarer with dense notes. That is the lexical grounding change this run can actually stand behind, and it is small.

The published 0.996 claim-support figure is a judge rate on 101 cells that returned claims, retrieval on, in EXP-20261114-004. This run did not recompute it. The lexical diagnostic does not reproduce a near-perfect grounding result. Money and number strings that are not in the notes remain common. See `FACTUAL_SCORER_AUDIT.md`.

## Copying is not style

Shared 12-grams with the held-out article are zero in the confirmation means, so the models are not pasting the prompted post. Shared 12-grams with the retrieved notes are zero on most drafts and very large on 4 or 5 drafts per arm. Those drafts can look stylistically closer because they are the author’s sentences. They are excluded from any claim that retrieval improved voice.

## Trade-off in one sentence

Dense retrieval reliably spends authorial style and perspective, shortens the draft, occasionally copies the notes, and does not produce a demonstrated drop in unsupported money or numbers. The no-retrieval checkpoint-250 draft is the better author-style output on the measurements this run completed.
