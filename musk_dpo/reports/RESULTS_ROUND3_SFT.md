# Musk round 3: SFT first, then DPO (the Lemkin recipe), val prompts, 2026-12-02

**Runs (Colab L4).**
- **sft**: multitask SFT from plain Llama 3.1 8B Instruct (4-bit), `scripts/train_sft.py`, data `musk_sft_train.jsonl`
  (sha 7f90fa9f): 3,130 rows = 1,414 "Write an X post in the style of Elon Musk about: {title}" (Lemkin's X
  instruction), 833 QA-passed briefs, 883 interview question -> Elon's answer (train interviews only). Loss only on
  Elon's text. lr 2e-4, 1 epoch, 196 steps, LoRA r16/a32, 22 min. Train loss 2.12, held-out eval loss 1.87.
- **sft_dpo**: DPO on top of sft, `scripts/train_dpo_on_sft.py`. Reference model = the same SFT adapter, frozen.
  Same data and settings as dpo_mixed (1,124 mixed pairs, sha 012f953f LF / 7cb4566e CRLF, same bytes otherwise;
  beta 0.1, lr 1e-5, 1 epoch, 141 steps), 19 min. Reward accuracy 1.0 from about step 11, final margin 5.6.

## Scores (142 val prompts, evaluator v2)

| | Base | DPO mixed (round 2) | **SFT** | SFT + DPO | Elon's real tweets |
|---|---|---|---|---|---|
| Sounds like Elon (style) | 0.339 | 0.630 | **0.778** | 0.895 | 0.763 |
| Sounds like Elon (all words) | 0.589 | 0.793 | 0.866 | 0.948 | 0.886 |
| Content similarity to real tweet | 0.730 | 0.655 | **0.793** | 0.716 | 1.000 |
| Says the same thing (NLI) | 0.448 | 0.430 | **0.667** | 0.536 | 0.978 |
| Contradicts the real tweet | 9.9% | 8.5% | 7.0% | 13.4% | 0% |
| Passed the gates | 139 | 142 | 138 | 141 | 142 |

Paired vs base (bootstrap 95% CI): sft style +0.438 (+0.386 to +0.489), content **+0.062** (+0.044 to +0.081);
sft_dpo style +0.556 (+0.503 to +0.607), content -0.015 (n.s.). sft vs dpo_mixed: style +0.148, content +0.138.

**No copying.** Share of outputs sharing a 6+ word run with any train-split Musk tweet: sft 1%, sft_dpo 1%, base 0%,
Elon's own held-out tweets 6%. No 8+ word runs for any model.

## Habits vs Elon (independent of the classifier)

| Share of posts with | Base | DPO mixed | SFT | SFT + DPO | Elon |
|---|---|---|---|---|---|
| hashtag | 26% | 29% | **0%** | 0% | 2% |
| "!" | 39% | 54% | **13%** | 32% | 16% |
| ALL CAPS word | 6% | 40% | **4%** | 3% | 2% |
| emoji | 0% | 1% | 0% | **48%** | 6% |
| ends without . ! ? | 34% | 87% | 34% | 98% | 52% |
| multi-line | 0% | 0% | 6% | 38% | 11% |
| median words | 19 | 11 | 17 | 15 | 18 |

## Reading the outputs

SFT reads like him and keeps the facts ("SN8 Starship has flaps & nosecone. Will be completed in ~1 week. Then
static fire, checkouts, another static fire & flight to 60k ft & back."; Elon: "SN8 Starship with flaps & nosecone
should be done in about a week. Then static fire, checkouts, static fire, fly to 60,000 ft & back."). It sometimes
invents a detail (a solar-roof "R-42 vs R-9" figure).

SFT + DPO is a caricature: it scores above the real tweets because it exaggerates his habits (emoji in 48% of posts,
"Prob", "w", line breaks, no final punctuation) and adds things ("Just need to fix some minor bug"). Contradictions
rise to 13%. DPO overfit again (margin 5.6, reward accuracy 1.0 early).

## Verdict

**SFT is the best Musk model**: style at the level of his real tweets (0.78 vs 0.76), the best content and NLI of
any model, and habits that match his. SFT + DPO scores higher on the classifier but overshoots into caricature; do
not present 0.90 as "more Elon than Elon". This mirrors the Lemkin finding that an SFT checkpoint is a strong base
and DPO must be tuned gently (Kevin: lr 5e-7 over many steps).

Next if time allows: gentler DPO on SFT (lr 1e-6 to 2e-6, beta 0.3, stop before reward accuracy saturates), then one
final run on test / chrono_test for the report.
