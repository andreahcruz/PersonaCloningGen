# Content-matched DPO results

Checkpoint 250 stays selected. The development panel is exploratory. The confirmation panel and the 32-topic test were not opened.

The preference file is `research_campaign/DPO_CONTENT_MATCHED_PAIRS.jsonl`, SHA-256 `7b06454ed946c3835029b08caa97affd7dd18aa9f31fa18a5361e14931c0c15a`. All 12 paraphrases passed the frozen length and instruction-echo rule. Policy and reference log probabilities matched at step 0. Checkpoint 250 was unchanged. The step-24 adapter directory hash is `44d190d726d81a77c089c9b690008dde99a7d0b1c747fd04c4c1a467f7e3a9be`.

## Training

At step 24 the mean chosen sequence log probability was 39.8 above initialization and the mean rejected sequence log probability was 87.0 below it. The mean preference margin was 12.7. The rejected side accounts for 0.686 of the absolute sequence movement. The replay of the original base rejections was 0.949 at the same step, with a margin of 26.9. Per token, the content-matched run moved chosen log probability by +0.062 and rejected log probability by −0.174. All 12 chosen sequences rose and all 12 rejected sequences fell. Preference accuracy was 23 of 24 optimizer steps. Final loss on the last pair was about 4.4e-8. The learning rate stayed 5e-6.

A larger margin is not a style result. This margin is smaller than the replay, and less of it comes from rejected-response suppression. The content-matched negatives did not reproduce the approximately 95 percent rejected-side share.

## Development generations

Lower style and perspective distances are closer to the October reference. Intervals are paired bootstrap, 10,000 resamples, seed 298.

| Arm | Full style | Perspective | Words | Sentence-final | Citations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.659 | 0.549 | 860 | 0.542 | 0.125 |
| Original DPO | 0.592 | 0.407 | 935 | 0.417 | 0.083 |
| Replay step 12 | 0.565 | 0.411 | 891 | 0.292 | 0.375 |
| Replay step 24 | 0.576 | 0.446 | 1021 | 0.333 | 0.125 |
| Content-matched step 12 | 0.604 | 0.494 | 735 | 0.375 | 0.208 |
| Content-matched step 24 | 0.630 | 0.520 | 746 | 0.333 | 0.333 |

Content-matched step 24 minus checkpoint 250, full style, is −0.029 [−0.154, +0.055]. Step 12 is −0.055 [−0.179, +0.028]. Both intervals include zero. First-200 and first-400 style, perspective, topic coverage, word count, repetition, sentence-final completion, and new-digit count also include zero against checkpoint 250. No development draft was empty.

Against the original adapter, content-matched step 24 is farther on perspective, +0.113 [+0.013, +0.213], and has more citation artifacts, +0.250 [+0.042, +0.458]. It introduces fewer digit strings that are absent from the title, −3.8 [−7.3, −0.5]. Full style against the original adapter includes zero, +0.038 [−0.048, +0.109].

Against replay step 24, the content-matched step-24 drafts are shorter by 275 words [−519, −24] and farther on perspective, +0.073 [+0.006, +0.147]. Full style includes zero, +0.054 [−0.001, +0.123]. Against replay step 12, full style is farther, +0.065 [+0.006, +0.123].

The content-matched negatives did not reproduce the full-article style separation that the original 12-pair adapter and its replay showed against checkpoint 250.
