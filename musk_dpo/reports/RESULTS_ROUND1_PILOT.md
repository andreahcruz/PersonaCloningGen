# Musk DPO pilot: first real result (val prompts)

**Run.** Adapter trained by `musk_dpo/scripts/train_dpo.py` (Pukhraj's script, commit 13a4258, clean worktree) on
the 101 length-balanced pairs. QLoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` @ f15c379f, no Lemkin adapter.
Settings: beta 0.1, lr 1e-5, 3 epochs, batch 1 x 8 accumulation, LoRA r16 / alpha 32. Colab L4, bf16, 278.5 s.
Training data SHA-256 (as cloned, LF line endings) e5b3d419. Final training loss 0.10, reward accuracy 1.0 from step 9,
margin 2.44. That says the adapter fits the training pairs, possibly too well; the test below is the real check.

**Evaluation.** Notebook 08 on the 142 val prompts. Same chat template, sampling (temperature 0.7, top-p 0.9,
120 new tokens) and seeds for both models. Real tweets are scored as the ceiling.

| | Base | DPO | Elon's real tweets |
|---|---|---|---|
| Sounds like Elon, style view (topic masked) | 0.295 | **0.444** | 0.786 |
| Sounds like Elon, all words | 0.541 | **0.651** | 0.890 |
| Content similarity to the real tweet | 0.730 | 0.706 | 1.000 |
| Says the same thing (NLI) | 0.448 | 0.425 | 0.978 |
| Contradicts the real tweet | 9.9% | **4.9%** | 0% |
| Passed the gates | 139/142 | 141/142 | 142/142 |
| Copied a training tweet | 0 | **0** | 0 |
| Median words | 19 | 15 | 17 |

**Paired, DPO minus base (142 prompts, bootstrap 95% CI, sign-flip p):**
- Style: **+0.149 (+0.091 to +0.209), p 0.0001.** DPO scores higher on 90 of 142 prompts and closes **30%** of the gap
  between the base model and the real tweets.
- All-words view: +0.110 (+0.071 to +0.150), p 0.0001.
- Content similarity: -0.024 (-0.041 to -0.008), p 0.004. Small but real.
- NLI "says the same": -0.023 (-0.094 to +0.049), p 0.54. No detectable change.
- Brief similarity: -0.046 (-0.062 to -0.031). DPO paraphrases the brief less, which a shorter, punchier post also does.

**Not a length effect:** in the 90 prompts where both posts are within 3 words of each other, the style gain is still
+0.138.

**What DPO learned that is NOT Elon (read the outputs, not just the score):**

| Share of posts with | Base | DPO | Elon |
|---|---|---|---|
| a hashtag | 26% | **41%** | 2% |
| "!" | 39% | 46% | 16% |
| "&" | 13% | 22% | 13% |
| no final punctuation | 35% | 72% | 52% |
| emoji | 0% | 0% | 6% |

DPO moved toward "casual social-media post". Part of that is Elon-like ("&", dropping the final period, shorter), and
part is not (hashtags, exclamation marks). Only 1 of the 101 training tweets has a hashtag, so the hashtags come from
the base model's idea of a casual post, not from the data. The style classifier does not penalize hashtags, which is
a blind spot to fix.

**Verdict.** The pilot works: DPO with neutral negatives makes the model measurably more Elon-like on unseen prompts,
without copying and with only a small content cost. It is far from the real tweets (0.44 vs 0.79), and it overshoots
on generic social-media habits.

**Next.**
1. More data: the full train split (about 520 length-balanced pairs instead of 101).
2. Mixed negatives (Kevin's planned arm): add the base model's own posts, which carry the hashtags and marketing tone,
   as extra rejected answers, so DPO learns "not generic social-media voice" too.
3. Fewer epochs (1 to 2): reward accuracy hit 1.0 at step 9 of 39.
4. Evaluator: add a "habits vs Elon" check (hashtag, "!", emoji, punctuation rates against the real tweets), so the
   classifier's blind spot shows up in the report.
5. Use test and chrono_test once, after these choices are made on val.
