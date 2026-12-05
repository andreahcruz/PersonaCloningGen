# Margin analysis

Margins are sequence sums, in nats: `(log π(y+) − log π_ref(y+)) − (log π(y−) − log π_ref(y−))`. Beta is 0.1 and is applied outside this margin, in the logistic loss. A positive margin means the policy prefers the chosen completion over the rejected one, relative to checkpoint 250. Per-token figures divide those sums by the completion length. They are diagnostics. The loss itself is not a token average.

Reference values were recomputed on each arm. Step 0 is a zero margin on every pair, and the loss is `log(2) = 0.6931471824645996`.

## Where the margin comes from

Panel means across the 12 pairs:

| Step | Short margin | Short chosen side | Short rejected side | Full margin | Full chosen side | Full rejected side |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6 | 100.7 | +6.0 | −94.7 | 95.6 | +11.8 | −83.8 |
| 12 | 192.1 | +9.7 | −182.3 | 194.8 | +18.9 | −175.9 |
| 18 | 240.4 | +11.7 | −228.6 | 246.9 | +22.5 | −224.4 |
| 24 | 267.8 | +13.1 | −254.7 | 274.7 | +23.9 | −250.8 |

Preference accuracy on the panel is 0 at step 0 and 1 at every later saved step, for both arms. The loss on the training step is already under 0.001 by step 6 in both arms and is numerically zero from step 9 onward. The gradient norm collapses with it. After the first pass, the logistic term is saturated.

The margin is almost entirely the rejected side. By step 24 the short arm has moved the chosen sequences by +13.1 nats in total and the rejected sequences by −254.7 nats. The full arm moves the chosen side further, to +23.9, and the rejected side to −250.8. The extra chosen-article tokens account for about 11 nats of chosen-side movement. They do not create a new rejected-side effect. Rejected lengths are identical in the two arms, and the rejected-side totals stay within about 4 nats.

Divided by length, the short chosen mean moves from −2.197 to −2.176 nats per token. The full chosen mean moves from −2.200 to −2.179. The rejected mean moves from −1.446 to about −1.81 on both arms. The policy is suppressing the rejected responses. It is not rebuilding the chosen articles token by token.

## On-step margins for the long article

`blog:236` is the pair whose chosen side changes length.

| | Step 2, first visit | Step 14, second visit |
| --- | ---: | ---: |
| Short margin | 0.999 | 31.53 |
| Short chosen / rejected sides | +0.060 / −0.939 | +4.03 / −27.50 |
| Full margin | 0.958 | 37.20 |
| Full chosen / rejected sides | +0.103 / −0.855 | +11.84 / −25.36 |
| Full chosen completion tokens | 5,062 | 5,062 |

On the second visit the full arm's chosen side is larger by about 8 nats, which is the long article moving a little under the same update budget. The rejected side is still the larger term. A 6.5-to-1 length ratio does not turn the update into a chosen-side update, because the loss saturates and the rejected sequence is the one the margin pushes down.

## What not to conclude

A higher full-arm margin is not evidence that the model learned the restored endings as a completion preference. The objective never compared a complete article with a truncated copy of the same article. It compared a longer authentic article with the original short rejected response. Most of the probability movement is on that rejected response, in both arms. The length change and the restored end-of-turn tokens are real differences in the supervised set. They are not isolated from the extra chosen tokens.
