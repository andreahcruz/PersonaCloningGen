# Musk evaluator

Scores posts written by a model (base, SFT, DPO, ...) from held-out briefs, and compares two models on the same
briefs. Kevin's Lemkin evaluator does not transfer: it measures closeness to Lemkin, so on Musk pairs it picked the
real tweet over a neutral rewrite only 37 to 55% of the time, and its blog length gate rejects 92% of real tweets.
This one is built for Musk tweets.

## What it measures

| Part | How | Why |
|---|---|---|
| **Style** (main number) | P(Musk) from a tweet classifier, "style" view: content words are masked, so it reads function words, punctuation and rhythm, not topic | does it sound like him |
| Style, all words | the same classifier with words and characters | a second view |
| **Content** | the held-out real tweet for that brief is the reference: embedding similarity, and NLI both ways (entailment, and contradiction as a red flag) | does it say what he said |
| Task | similarity to the brief | did it do what was asked |
| Gates | 3 to 280 words (Kevin's X band); no "Here is a tweet:" wrapper; no 8-word echo of the brief; no copy of a Musk **train** tweet (an 8-word run, or the whole tweet) | memorizing or wrapping does not count |

Per model: gate pass rate, means over all outputs and over gate-passing outputs. Two models: a paired difference per
metric with a 95% bootstrap interval and a sign-flip p value (the same stats code as the Lemkin work).

## Is the classifier any good? (checked on data it never trained on)

Trained on train-split tweets only (Musk's own posts vs Jason Lemkin's X posts, plain Llama 3.1 8B text and generic
base-model posts). The 300 pilot tweets were kept out so they could test it.

| View | Musk vs other writers (held-out val AUC) | Real tweet beats its neutral rewrite | Real tweet beats the base model's post from the same brief |
|---|---|---|---|
| style | 0.94 | 76% of 145 pairs | 85% of 252 pairs |
| all | 0.99 | 81% | 87% |

Self-test of the whole evaluator on pilot data (`../eval_selftest/`): real tweets score 0.78 on style, neutral
rewrites 0.63, the base model 0.30. Shuffled outputs (wrong topic) keep their style score but drop to 0.10 content
similarity with 41% contradictions. "Here is a tweet:" outputs all fail the wrapper gate, and real train tweets fail
the copy gate. So style and content are measured separately, and each one catches what it should.

## Files

| File | What |
|---|---|
| `train_style_classifier.py` | trains the classifier and writes `model/` (two .joblib files and `model_card.json` with all validation numbers) |
| `make_eval_input.py` | picks the held-out tweets (tier A of val, test and chrono_test, without the 14 near-duplicates of train) -> `../data/eval_input.jsonl` |
| `make_eval_prompts.py` | turns the Colab "briefs_only" run into `../eval/eval_prompts_{val,test,chrono_test}.jsonl` and the private `../eval/eval_refs.jsonl` |
| `generate_eval_outputs.py` | runs one model on a prompt file, the same way for every model (Colab GPU) |
| `musk_eval.py` | scores and compares |
| `stats.py`, `textprep.py` | shared with the Lemkin authorship classifier |

## Easiest: notebook 08 (Colab, charts included)

`../notebooks/08_musk_eval.ipynb` does generate, score and charts in one run.

1. Upload `../upload/musk_eval_bundle.zip` (evaluator code, portable classifier, copy index, prompts and references,
   with checksums) to `My Drive/colab research/musk_dpo/`, and put the adapter folder on Drive (for example
   `musk_dpo/adapters/dpo_adapter`).
2. Open the notebook, set `MODELS` (the base model plus one or more adapters) and `SPLIT` (`val` while trying
   things), then Run all.
3. You get four charts (scorecard, score distribution, paired difference with 95% interval, prompt by prompt), an
   example table, and a short plain-language readout. Everything is saved to `outputs/musk_eval_<split>/results/`.

The classifier ships as a portable export (`portable_classifier.py`): the same scores in any scikit-learn version,
checked to 1e-15 against the pickled model. Self-tests: `selftest_notebook_eval.py` (the whole notebook on CPU with
a fake generator) and `portable_classifier.py check`. Charts on the laptop: `plot_eval.py`.

## How to use it (scripts, without the notebook)

1. **Evaluation briefs (once, Colab).** Upload `../data/eval_input.jsonl` to `My Drive/colab research/musk_dpo/`.
   In notebook 07 set `MODE = "briefs_only"` and run all (about 15 to 25 minutes on an L4). Download
   `outputs/musk_eval_briefs/`, then run
   `python -X utf8 make_eval_prompts.py --gen ../musk_eval_briefs/generations.jsonl`.
2. **Generate (Colab, per model).**
   `python generate_eval_outputs.py --prompts eval_prompts_val.jsonl --out out_base.jsonl` for the base model, and
   the same with `--adapter <folder> --out out_dpo.jsonl` for a trained adapter.
3. **Score (laptop, a few minutes).**
   `python -X utf8 musk_eval.py --prompts ../eval/eval_prompts_val.jsonl --refs ../eval/eval_refs.jsonl --model base=out_base.jsonl --model dpo=out_dpo.jsonl --compare base dpo --include-reference --out ../eval/results_val`

**Rules:** use the **val** prompts while choosing settings or checkpoints. Use **test** and **chrono_test** once, for
the final comparison. Never give `eval_refs.jsonl` to a model.

## Limits

- The classifier is a proxy for style, not proof of authorship. Its negatives are Lemkin's X posts and plain Llama
  text; a model could find a third style that is neither Musk nor these and still score high. The content and gate
  checks limit that, and it is worth reading a sample of outputs by hand.
- Musk's tweets in the training data run up to September 2024. chrono_test checks whether a model's style holds for
  later posts.
- The references are single tweets. Similarity to one reference rewards saying the same thing, not every good way to
  answer the brief.
- Briefs are made from the real tweets, so they describe them closely. Kevin's doc also asks for independently
  written prompts later.
