# Development results

Scored on the 24 frozen development title-only prompts. Confirmation topics were not generated. The 32-topic final test was not read.

Inference prompt for every arm: “Write a blog post in the style of Jason Lemkin about: {title}”. No content plan and no article body was given to the generator.

Paired differences are the right-hand arm minus the left-hand arm. Lower style and perspective distances are closer to the reference profile. Seed 298. n = 24 unless noted.

## Arm means

| Arm | Full style | First 200 words | Perspective | Topic coverage | Words | Tokens | Sentence-final | Citation artifact | EOS / length cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| checkpoint 250 | 0.622 | 0.655 (24) | 0.452 | 0.811 | 714 | 949 | 0.500 | 0.167 | 21 / 3 |
| title | 0.641 | 0.724 (21) | 0.534 | 0.874 | 876 | 1152 | 0.500 | 0.208 | 20 / 4 |
| content | 0.622 | 0.708 (21) | 0.602 | 0.827 | 497 | 684 | 0.458 | 0.167 | 23 / 1 |

Repetition is about 0, 0.002, and 0. Source 8-gram means are 0.208, 0.125, and 0.125.

## Content minus checkpoint 250

Full style −0.001 (interval −0.101 to +0.090). First-200 style +0.040 (21 pairs; interval −0.026 to +0.105). Perspective +0.150 (interval +0.042 to +0.266). Topic coverage +0.016. Words −217 (interval −398 to −47). Sentence-final −0.042. Citation rate 0.000. Source 8-grams −0.083.

## Title minus checkpoint 250

Full style +0.019 (interval −0.111 to +0.177). First-200 style +0.088 (21 pairs; interval +0.005 to +0.177). Perspective +0.082. Topic coverage +0.063. Words +162. Sentence-final 0.000. Citation rate +0.042. Source 8-grams −0.083.

## Content minus title

Full style −0.020 (interval −0.197 to +0.114). Perspective +0.068 (interval −0.123 to +0.245). Topic coverage −0.047. Words −379 (interval −548 to −210).

## Gate

Neither continuation clears the frozen development rule. The required full-style gain of 0.05, with the interval below zero, is absent for both. Perspective is worse than checkpoint 250 by more than 0.05 for both. The title arm’s first-200 interval is [+0.005, +0.177]. That interval excludes zero. It is not entirely above +0.05, so the first-200 loss guard does not fire. Confirmation stays closed.

## Closed run

Content adapter SHA-256 `ab26f778dc3134166856b8937d75901ca1f2c0939af9feaf4801405212406978`. Title adapter SHA-256 `0ed10bb6692a03b10d7afc0a22786ad92467fbc3c5c542d5d3c36fb17fe5ac03`. Both finished 104 optimizer steps on the same 1,658 documents. Checkpoint 250 remains selected. The 24 confirmation topics were not used. Prior drafts were not regenerated.
