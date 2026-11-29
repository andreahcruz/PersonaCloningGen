# Improving checkpoint-250 without retraining it

Kevin asked us to try methods from the reading list on top of the checkpoint-250 adapter and see if any of them make
the drafts sound more like Jason Lemkin. The rules were simple: don't touch checkpoint-250, don't touch the frozen
October evaluator, use only the 12-title validation panel, and never use the final test set to pick anything.

This folder has everything we built for that: the Colab notebooks, the scripts that score and select drafts, and
the numbers. Short version: most methods didn't help, but **picking the best of a few ckpt-250 drafts did**, and it
held up when we ran it again on fresh drafts.

## What we tried and how it went

All scores use Kevin's frozen evaluator (`october-2026.v1`) on the 12 validation titles x 2 seeds (24 drafts).
Lower style and perspective distance means closer to Lemkin.

| What | Drafts | Style | Perspective | Passed gates | Verdict |
|---|---|---|---|---|---|
| Base Llama 3.1 8B (no adapter) | 24 | 1.694 | 0.819 | 7 | baseline |
| ckpt-250, raw | 24 | 0.696 | 0.609 | 10 | |
| **ckpt-250 + footer trim + finish (our control)** | 24 | **0.703** | **0.584** | **23** | the bar to beat |
| ckpt-250 + length hint ("about 600 words, no title line") | 24 | 0.624 | 0.554 | 24 | better, but not significant on its own (p = 0.11) |
| RAGs-to-Style, 3 retrieved examples | 24 | 0.963 | 0.813 | 16 | worse |
| ZeroStylus (adapted) | 2 (trial) | 1.473 | 0.653 | 2 | much worse, stopped |
| APR paraphrasing | 30 paraphrases | further from Lemkin than the originals | | | not useful as training data |
| PerFine (4 setups, critic up to Qwen 7B) | 4 per setup | 0.55 to 0.65 vs 0.552 control | | | no gain |
| LOGIC (4 levels, outline then write) | 4 per level | 0.61 to 0.67 vs 0.552 control | | | worse |
| **Best-of-4, two train-only judges** | 24 | **0.579** | 0.579 | **24** | **works** |
| **Best-of-4, repeated on fresh drafts** | 24 | **0.574** | 0.526 | **24** | **confirmed** |

Why PerFine and LOGIC didn't work for us: ckpt-250 was trained on one short prompt. When we put an outline or a
critic's feedback into the prompt, it drifts away from what it learned and the style gets worse. Both papers also
measure content and structure, while our evaluator mostly measures voice. More details are in the run manifests
under `results/`.

## The approach that worked: best-of-N

The idea is boring on purpose. We leave ckpt-250 alone and give it the prompts it already handles well, generate a
few drafts per title, and let two judges pick one. Neither judge ever sees the held-out references or the frozen
scores.

1. **Generate candidates.** We added a `CANDIDATE` setting to notebook 1 (`01_generate_drafts.ipynb`). It samples
   the same panel again with a new seed (`panel seed + 1000 x CANDIDATE`) and saves to a new folder, so earlier runs
   are never overwritten. We ran it with Kevin's one-line prompt (`VARIANT = "control"`) and with his length-hint
   wording (`VARIANT = "length_hint"`), two candidates each, so every title+seed gets 4 drafts.
2. **Clean them the same way as the control.** `trim_footers.py` removes the scraped website footers ckpt-250
   learned from the training blogs, and `finish_drafts.py` drops a cut-off last sentence and keeps drafts inside the
   1,200-word band.
3. **Judge 1: style profile from training blogs** (`selector_check.py`). The same surface counts Kevin's
   `voice_distance.py` uses, but measured against 211 train-owned Lemkin blogs. It has a check that no held-out post
   gets in. It agrees with the frozen score (rank correlation 0.77 to 0.91 across our three checks), which is why it works as a selector.
4. **Judge 2: authorship classifier, half A** (`classifier/classifier_halves.py`). We split the training data into
   two halves by post. Half A helps pick, half B is only used to check the result afterwards.
5. **Pick** (`bestofn.py`). For each title+seed, take the draft with the best combined rank across both judges.
   Using only judge 1 scores even better on the frozen metric (0.553), but the classifier then drops below the
   control, which looks like gaming the metric rather than sounding more like Lemkin. Using both avoids that.

### Results

| Comparison (12 titles, paired) | Style difference | 95% CI | p |
|---|---|---|---|
| Best-of-4 vs control, first run | -0.125 | -0.198 to -0.055 | 0.004 |
| Best-of-4 vs control, fresh drafts | -0.129 | -0.207 to -0.060 | 0.007 |
| Best-of-4 vs the fresh control drafts (same seeds) | -0.143 | -0.324 to -0.036 | 0.0005 |
| Best-of-4 vs a random pick from the same 4 drafts, first run | -0.093 | -0.138 to -0.049 | 0.002 |
| Best-of-4 vs a random pick from the same 4 drafts, fresh drafts | -0.095 | -0.182 to -0.042 | 0.0005 |

The random-pick rows matter: a random pick uses the same compute, so the gain comes from the selection, not just from
having more drafts. Classifier half B (never used to pick) also scores the picks a bit higher than the fresh control
drafts (+0.05, 9 of 12 titles, p = 0.08) and clearly higher than a random pick (+0.06, p = 0.013). Halves A and B agree
closely (r = 0.98), so treat B as a sanity check, not an independent judge.

### What it costs, and a cheaper option

Best-of-4 means about 4 times the generation time. Selection itself takes seconds on a CPU. On Colab, 24 drafts took
roughly 35 to 60 minutes with the control prompt and 55 to 90 minutes with the length hint, depending on the GPU.

We checked smaller versions with the drafts we already had (averages over the available replicates, not separately
significance-tested):

| Option | Cost | Style | Classifier B |
|---|---|---|---|
| Single control draft | 1x | 0.717 | 0.640 |
| Best-of-2, both with Kevin's prompt | 2x | 0.597 | 0.648 |
| Best-of-2, one control + one length hint | 2x | 0.589 | 0.624 |
| Best-of-4 | 4x | 0.576 | 0.686 |

So best-of-2 with Kevin's own prompt gets most of the style gain at half the cost and doesn't need the length hint.
Best-of-4 is the only one that clearly moves the classifier too.

## Limits

- Everything here is on the 12-title validation panel. The final test set was never used.
- The pick rule (both judges) was chosen after looking at the first 2-draft results on these same titles. That's
  why we froze it and reran on fresh seeds before calling it real.
- Judge 1 uses the same kind of features as the frozen evaluator (with different reference posts), so part of its
  agreement is by design. The classifier is the check against that.
- PerFine and LOGIC pilots were 4 drafts each on a T4, so they show direction, not proof.

## Folder layout

- `notebooks/` notebooks `01` to `06`, the scripts that build them (`build_notebook*.py`), their self-tests
  (`selftest*.py`, which run on a CPU with a tiny model), and the scoring and selection scripts.
- `classifier/` the two classifier scripts. They run from inside the `authorship_classifier/` folder of the
  `vb-puk-28-authorship-classifier` branch, which has the classifier code and the Colab plain-Llama negatives.
- `results/` scores and run settings only: `summary.json`, `scores_per_draft.csv` and `manifest.json` per run. No
  draft text, no blog text.

Not included, on purpose: Kevin's private evaluator pack (`teammate_score_pack/`), the Lemkin blog data and split
files, the generated drafts and the Colab call caches. The repo is public and those either belong to Kevin or contain
Lemkin's writing.

## How to rerun best-of-4

1. Put the notebook and the panel file in `My Drive/colab research` (with the checkpoint-250 adapter files), then run
   notebook 1 four times: `VARIANT = "control"` with `CANDIDATE = 0` and `1`, and `VARIANT = "length_hint"` with
   `CANDIDATE = 0` and `1`. Download the `outputs/` folders into `results/`.
2. Trim and finish each run:
   `python -X utf8 trim_footers.py --in <run>/drafts.jsonl --out <run>_trimmed/drafts.jsonl`, then
   `python -X utf8 finish_drafts.py --in <run>_trimmed/drafts.jsonl --out <run>_trimmed_finished/drafts.jsonl`
3. Score the candidates with both judges: `selector_check.py --set name=file ...` and, from the classifier folder,
   `classifier_halves.py --set name=file ...`
4. Pick and compare: `bestofn.py --set ... --judge <selector per_draft.jsonl> --clf <classifier per_draft.jsonl>`,
   then `score_drafts.py` on the picked drafts against the control.

`score_drafts.py`, `selector_check.py` and `score_apr.py` need Kevin's evaluator pack in `colab_research/teammate_score_pack/`.
