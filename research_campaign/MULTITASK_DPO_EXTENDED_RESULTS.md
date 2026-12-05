# Multitask DPO continuation results

Date 2026-11-29. Experiment `EXP-20261129-001-dpo-multitask-extend`. Pass 3 only. Passes 4 and 5 were not started.

## Endpoint

Step 12,000 adapter `3d89ba07e755b9496f7abfa4939527a097c103a4f98afed9339b3c30173625de`. Optimizer `1ace72a779e967af211d3dc9d6db5cd2ec6da15c53146d1558e752f6b4281c72`. Resume source remained pass 2 `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Pairs remained `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. Checkpoint 250 was unchanged. Learning rate stayed 5e-7.

Recorded loop time was 12,890.5 seconds. The shell wall clock was 12,911 seconds. Mean step time was 2.622 seconds. Peak device memory was 15,632 MiB. Shared memory stayed 0. Adapter L1 from the pass-2 resume point was 105.27 at step 12,000.

All 4,000 pass-3 visits had pre-update loss below 0.001. Mean gradient norms were about 0 for articles, 6e-6 for continuations, 7.5e-5 for openings, 1.7e-5 for LinkedIn, and 7.6e-5 for X. Mean update norms were about 1.2e-5 to 2e-5. Chosen sequence deltas stayed negative and rejected deltas stayed large and negative. The third pass did not show a renewed X gradient of the size seen on the second visit of the original run.

## Development means

Lower is closer for style and perspective. Pass 3 on the reused 24-title panel: full style 0.6074, first-200 0.6701, first-400 0.5641, perspective 0.5707, topic coverage 0.8165, words 841.0, citations 0.208, source overlap 0.083, new digits 19.04, repetition 0.00032, sentence-final 8/24, token cap 7/24, end of turn 17/24.

Pass 2 means on the same panel were full style 0.5404 and perspective 0.4486.

## Pass 3 minus pass 2

Full style +0.067 [+0.002, +0.131]. Perspective +0.122 [+0.020, +0.223]. Both intervals exclude zero and favor pass 2. First-200, first-400, topic coverage, repetition, citations, source overlap, words, digits, sentence-final punctuation, and token-cap rate all have intervals that include zero.

The frozen ending classifier, which is not a gate, marked 2 of 24 pass-3 drafts high-confidence incomplete: one dangling punctuation mark and one dangling function word. Fourteen drafts were abstentions. Eight had a sentence-final mark. Seven hit the token cap. Natural end of turn is not treated as substantive completion.

## Other contrasts

Pass 3 minus checkpoint 250: style −0.052 [−0.180, +0.041] and perspective +0.022 [−0.079, +0.124]. Both include zero. Pass 3 does not keep the style separation that pass 2 had against checkpoint 250.

Pass 3 minus the original 12-pair adapter: style +0.016 [−0.072, +0.089] includes zero. Perspective +0.164 [+0.059, +0.259] excludes zero and favors the original adapter.

Pass 3 minus full-blog pass 1: style includes zero. Perspective +0.137 [+0.042, +0.238] excludes zero and favors blog pass 1.

Pass 3 minus multitask pass 1: style and perspective both include zero.

The Qwen judge was not used. The confirmation panel and the 30-topic gold file were not opened.
