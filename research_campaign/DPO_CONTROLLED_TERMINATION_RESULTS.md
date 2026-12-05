# Controlled termination results

Experiment `EXP-20261127-002-dpo-controlled-termination`. One training run. Checkpoint 250 stays selected. No adapter is promoted. The Qwen completion judge was not used. This run does not establish better real-world coherence or better substantive completion.

## What was trained

Twelve frozen pairs. Six premature cuts (`blog:1`, `blog:51`, `blog:55`, `blog:57`, `blog:60`, `blog:61`) and six redundant endings (`blog:62`, `blog:65`, `blog:66`, `blog:68`, `blog:69`, `blog:70`). Each family is distinct. None of these ids, and none of the 24 diagnostic families, appear in the earlier DPO preference files. The diagnostic articles can still have been in checkpoint 250's SFT data. They are preference-held-out only.

Category A cuts are token prefixes that re-encode exactly. The markers that survived the token check were `while` on four pairs, `when` on one, and `if` on one. Each cut stops inside the clause. Category B appends the concluding sentence or the closing pair a second time. Chosen-to-rejected completion ratios are 1.49 to 2.71 on the premature pairs and 0.98 to 1.00 on the redundant pairs. Nothing was truncated. The context ceiling is 3131 tokens, the longest packed sequence.

The policy and the reference are the original DPO adapter, directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. That directory was unchanged after training. Checkpoint 250's safetensors hash was unchanged. Step 0 policy and reference log probabilities matched (gap 0). Beta 0.1, AdamW at 5e-6, 24 steps, sequence-summed chunked loss. Step 24 adapter hash `b80af9d9c147c78d51e673a56f5afd647e548d405cd6c6b54be6562556223006`. Training took 245 seconds after a 20-second reference pass. Peak allocated memory was 8319 MiB. Device memory peaked at 11587 MiB. Shared memory stayed 0. Every gradient was finite.

The 1e-3 absolute gradient test and the 0.01 relative-L2 gate from the earlier numerical follow-up remain failed. Matching probabilities at step 0 does not reopen those gates.

## Training dynamics

Margins below are raw sequence log probabilities in nats, before multiplication by beta 0.1. Panel preference accuracy is 6/6 in both categories from step 6 onward. On the optimizer steps themselves, category A had a positive margin on 10 of 12 steps (step 1 was exactly 0 and step 2 was -0.63). Category B was positive on all 12.

At step 24, category A (premature cut):

| Quantity | Step 0 | Step 24 |
| --- | ---: | ---: |
| Chosen sequence delta | 0 | +93.0 |
| Rejected sequence delta | 0 | +6.6 |
| Raw margin | 0 | +86.3 |
| Rejected-side share | — | 0.067 |
| Chosen per-token logprob | -1.849 | -1.799 |
| Rejected per-token logprob | -1.971 | -1.965 |
| Chosen ending end-of-turn | -2.10 | -1.22 |
| End-of-turn at the cut | -21.88 | -22.13 |

The rejected sequence is the shared prefix plus an end-of-turn token. Its sequence log probability rose, because the shared prefix rose. The end-of-turn token at the cut moved only -0.25 nats, from a probability that was already about `exp(-22)`. The +86 nat margin is the continuation after the cut, not a meaningful change in the stop token at the interruption. Mean gradient norm on these steps was 43.7 before the clip of 1.0. Mean loss was 0.283.

At step 24, category B (redundant continuation):

| Quantity | Step 0 | Step 24 |
| --- | ---: | ---: |
| Chosen sequence delta | 0 | +9.8 |
| Rejected sequence delta | 0 | +1.9 |
| Raw margin | 0 | +7.8 |
| Rejected-side share | — | 0.165 |
| Chosen per-token logprob | -1.922 | -1.916 |
| Rejected per-token logprob | -1.916 | -1.915 |
| Chosen ending end-of-turn | -1.66 | -0.91 |
| End-of-turn after the repeated ending | -1.22 | -0.72 |

Both end-of-turn positions became more likely. The repeated ending's stop token rose by about 0.50 nats, so the update did not specifically withhold the stop after the duplicate. The sequence margin of +7.8 nats is the duplicated span becoming less likely while the shared article becomes more likely. That is the repetition shortcut the protocol allowed for. Mean gradient norm was 8.9. Mean loss was 0.558. Per-token probabilities barely moved in either category. The large category A margin is a long sequence sum.

## Held-out diagnostic probabilities

Twenty-four additional admitted train families. Interruption markers were `when` (10), `that` (4), `if` (3), `because` (2), `while` (2), `and` (2), and `which` (1). Two articles have unconventional stored endings (`blog:77`, `blog:86`). Paired intervals are across the 24 families, seed 298. The principal contrast was step 24 minus the original DPO adapter.

Mean end-of-turn log probability:

| Context | Checkpoint 250 | Original DPO | Step 12 | Step 24 |
| --- | ---: | ---: | ---: | ---: |
| Interrupted prefix | -22.70 | -22.75 | -22.91 | -22.93 |
| Authentic next token there | -1.87 | -1.88 | -1.90 | -1.90 |
| Interior sentence boundary | -14.45 | -15.50 | -15.55 | -15.40 |
| Natural ending | -1.26 | -1.89 | -1.59 | -1.31 |

Step 24 minus original DPO:

- Interrupted end-of-turn: -0.189 [-0.270, -0.093]. The predeclared sign is met. The level stays near -23, so the probability of stopping at the cut was already negligible and stays negligible.
- Authentic next token: -0.012 [-0.091, +0.054]. The interval includes zero. The predeclared rise is not met.
- Natural ending: +0.579 [+0.412, +0.766]. The predeclared sign is met. In probability, that is about 0.15 to about 0.27.
- Ending change minus interior change: +0.483 [+0.270, +0.717]. The interior change itself is +0.096 [-0.011, +0.224] and includes zero. The stop token was not pushed down everywhere. This is not uniform suppression.

The two unconventional endings stay unlikely places to stop. Step 24 end-of-turn log probabilities are -6.60 and -9.77, versus -8.07 and -10.38 for the original adapter. Two families are too few for an interval. They were not pushed up to the conventional-ending level.

These are teacher-forced measurements on constructed prefixes. They are not a measurement of whether a freely generated article is substantively complete.

## What this does and does not show

The preference update changed the training sequences. On held-out constructed contexts, stop probability rose at stored endings and did not rise at cuts. The authentic continuation token did not become more likely. The cut was already a near-zero stop. Category B also downweighted a repeated sentence, so part of that gain is an anti-repetition shortcut.

Style at step 24 stayed inside the descriptive +0.05 line against the original DPO adapter. Perspective did not. Details are in `DPO_TERMINATION_STYLE_PRESERVATION.md`. Because perspective deteriorated, this result does not authorize another repair run.

Substantive completion is still unresolved. There is still no valid completion judge. Sentence-final punctuation on the development drafts is descriptive only: 14 of 24 at step 24, 12 of 24 at step 12, 10 of 24 for the original adapter, and 13 of 24 for checkpoint 250.
