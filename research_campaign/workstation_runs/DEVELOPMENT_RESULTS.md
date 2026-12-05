# Development results

Checkpoint 250 remains the selected adapter. The 24 confirmation topics were not used. The 32-topic test was not used.

`EXP-20261122-008` compared three arms on the 24 frozen development titles: copied checkpoint 250, the new identifier transfer, and the existing no-prefix transfer. October full style moved away by +1.262 for the identifier arm and +1.314 for the no-prefix arm. Both intervals are above zero. Perspective and first-200 style also failed the frozen guards. Topic coverage, citation rate, sentence completion, and source overlap did not fail those guards.

Against the no-prefix adapter, the identifier changed first-200 style by −0.307, interval entirely below zero, and topic coverage by +0.125, interval above zero. Full style changed by −0.052, and that interval includes zero. Both arms are about 260 words shorter than checkpoint 250.

The table and the one-row reading are in `experiments/EXP-20261122-008-styleadapted-identifier/DEVELOPMENT_RESULTS.md`.
