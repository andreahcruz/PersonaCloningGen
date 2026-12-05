# Remaining experiment budget

The provisional cap was four further DPO training runs. All four have been used.

1. Direct DPO, `EXP-20261127-001-dpo-direct-and-completion`.
2. Controlled termination, `EXP-20261127-002-dpo-controlled-termination`.
3. Length-normalized DPO, `EXP-20261127-003-dpo-length-normalized`.
4. Combined DPO plus chosen-response SFT, `EXP-20261127-004-dpo-sft-combined`.

The earlier recommendation to leave the fourth run unused was superseded by an explicit authorization to train one combined objective and to prepare a scaling plan without executing it. That authorization is now spent. No further training starts from this file.

## What the fourth run added

`lambda_sft` was fixed at 24.288 before any optimizer step. The DPO loss saturated by step 13. The weighted SFT gradient remained about 50 to 70 afterward. Mean chosen-sequence reinforcement at step 24 was +79.4 nats, against +23.9 for full-document DPO. Mean rejected suppression was -63.4, against -250.8. On the 24 development titles, full-article style against the matched full-document adapter is +0.077 [+0.027, +0.128]. Perspective is +0.010 [-0.101, +0.117]. Stronger authentic-response reinforcement coincided with a worse full-article style score.

## What length normalization had already shown

On the matched full-document pairs, dividing by supervised length and rescaling by `L0` 685 reduced reinforcement of the 5062-token chosen article from +140 nats to +33 nats. It increased that pair's rejected-side share from 0.73 to 0.93. Style and perspective against full-document DPO included zero. The termination branch stays closed.

## Scaling

The user then authorized one separate 128-pair standard DPO run. That run is `EXP-20261127-005-dpo-scale-128`. It did not establish a style or perspective gain over 12-pair full-document DPO. The predeclared rule declines a 512-pair run. The 512-pair and full-corpus experiments remain unauthorized. Checkpoint 250 stays selected pending an unused evaluation set.
