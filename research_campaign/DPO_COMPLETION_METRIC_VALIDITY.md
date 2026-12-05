# Completion-metric validity

The rubric and the training gate were written to `config/RUBRIC.json` and `config/DECLARED_BEFORE_JUDGMENT.json` before any Qwen call. The judge is local Ollama `qwen2.5:14b`, temperature 0, seed 298. The prompt contains the title and the draft. It does not contain the arm or the training method. Drafts longer than 900 words are shown as the first 350 words and the last 450, with the middle omitted. Every response parsed as JSON. These judgments are not human ground truth.

## Diagnostic set

Seven constructed texts, plus a repeat of the first four, from admitted train blogs `blog:1`, `blog:8`, `blog:9`, and `blog:10`. Those families are outside the 12 preference pairs and outside the development-topic families. Expected labels were stored with the texts before the judge ran.

| Kind | Expected unfinished | Judge unfinished | Other flag |
| --- | --- | --- | --- |
| Authentic ending excerpt | no | yes | unresolved argument |
| Intentional fragment | no | no | fragment |
| Unconventional closer | no | no | fragment, not the unconventional flag |
| Clearly interrupted sentence | yes | yes | interrupted sentence |
| Interrupted argument | yes | yes | interrupted and unresolved |
| Redundant continuation | no | yes | redundant was also set |
| Contradictory passage | no | yes | contradiction flag stayed false; interrupted was set |

Four of seven primary checks passed. The four repeats agreed on the unfinished bit. The predeclared usability rule required at least five of seven primary checks and repeat agreement. `metrics/validity.json` records `usable_for_the_training_gate: false`.

## What the judge can and cannot do

It marks an obvious mid-sentence cut and a cut-off argument as unfinished. It does not mark the short intentional fragment or the unconventional closer as unfinished. It also marks the real article ending as an unresolved argument, marks the redundant continuation as unfinished even while noticing the repetition, and misses the planted contradiction.

The failure that matters is the authentic ending. A judge that calls a real Lemkin ending unfinished will also call Lemkin-like drafts unfinished. That is what the development audit then does: checkpoint 250 is unfinished on 17 of 24, and the base model, which writes shorter conventional paragraphs, is unfinished on 4 of 24. The instrument is sensitive to this author's endings, not only to damaged text.

Because the validity rule failed, the numeric training gate was not used. Targeted completion training was not started.
