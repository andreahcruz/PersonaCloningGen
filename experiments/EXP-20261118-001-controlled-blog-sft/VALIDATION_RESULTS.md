# Validation results

Thirty-two frozen prompts, 16 Dear SaaStr and 16 conventional, scored after training. Style references were other validation articles that were not prompts: 162 Dear SaaStr and 483 conventional. Those counts are large enough to rank the checkpoints. The same prompts, seeds, and decoding settings were used for every arm: temperature 0.7, top-p 0.9, repetition penalty 1.15, 2,008 new tokens, retrieval off. Generation took 93.5 minutes. Checkpoint 250 was not modified. Its hash remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

## Means by format

Dear SaaStr, 16 prompts:

| Arm | Style | First 200 words | Perspective | Topic words | EOS | Sentence-final | Dear open | Words | Citation artifacts | Source 8-gram drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.701 | 0.849 | 0.579 | 0.899 | 15 | 9 | 16 | 562 | 0 | 5 |
| Step 50 | 0.804 | 0.858 | 0.625 | 0.965 | 15 | 14 | 15 | 518 | 0 | 6 |
| Step 100 | 0.724 | 0.822 | 0.584 | 0.918 | 15 | 9 | 16 | 484 | 3 | 8 |
| Step 150 | 0.687 | 0.786 | 0.525 | 0.955 | 16 | 8 | 16 | 685 | 0 | 8 |
| Step 200 | 0.743 | 0.815 | 0.543 | 0.935 | 15 | 13 | 16 | 683 | 2 | 6 |
| Step 215 | 0.674 | 0.867 | 0.578 | 0.951 | 15 | 12 | 16 | 627 | 2 | 8 |

Conventional essays, 16 prompts:

| Arm | Style | First 200 words | Perspective | Topic words | EOS | Sentence-final | Dear open | Words | Citation artifacts | Source 8-gram drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.662 | 0.831 | 0.584 | 0.786 | 12 | 6 | 3 | 730 | 3 | 0 |
| Step 50 | 0.724 | 0.806 | 0.652 | 0.753 | 14 | 10 | 2 | 741 | 3 | 0 |
| Step 100 | 0.679 | 0.780 | 0.560 | 0.803 | 12 | 7 | 2 | 804 | 1 | 0 |
| Step 150 | 0.652 | 0.783 | 0.739 | 0.825 | 14 | 10 | 2 | 832 | 5 | 0 |
| Step 200 | 0.718 | 0.796 | 0.533 | 0.774 | 11 | 7 | 4 | 960 | 4 | 0 |
| Step 215 | 0.673 | 0.795 | 0.537 | 0.781 | 15 | 8 | 4 | 911 | 4 | 0 |

Topic coverage is the share of long title words that appear in the draft. It is a lexical check, not the October judge. Citation artifacts are `t.co`, `pic.twitter.com`, or an `http` URL present in the draft and absent from the prompted article. Repeated 8-gram rates inside the drafts stayed near zero.

## Step 215 against checkpoint 250

This is the closest checkpoint, and it is still not a demonstrated improvement.

- Pooled style −0.008 [−0.080, 0.073]. Dear −0.028 [−0.097, 0.043]. Conventional +0.011 [−0.111, 0.155].
- Pooled first-200-word style −0.022 [−0.097, 0.051] on 31 drafts. One Dear SaaStr draft was under 200 words.
- Pooled perspective −0.024 [−0.115, 0.069]. Dear −0.001 [−0.135, 0.128]. Conventional −0.046 [−0.180, 0.084].
- Pooled topic-word coverage +0.024 [−0.036, 0.078].
- Pooled sentence-final rate +0.156 [−0.063, 0.375].
- Pooled source 8-gram count +0.75 [0.125, 1.563]. The increase is in Dear SaaStr drafts: +1.5 [0.250, 2.938]. Conventional source overlap stayed at zero.
- Pooled citation-artifact rate +0.094 [−0.063, 0.250].

`validation_conventional_22` is a weekly video list. Its title does not match the session-roundup exclusion, so the frozen sample kept it. It is one conventional prompt, not a reason to rescore.
