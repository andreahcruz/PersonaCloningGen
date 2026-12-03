# Musk persona: data, training, evaluation and results

Can Llama 3.1 8B write like Elon Musk? This folder has the whole Musk pipeline, following the Lemkin recipe (SFT
first, then DPO): data prep for tweets, interviews and long-form posts, training data, Colab notebooks and scripts,
the Musk evaluator, and every result so far.

## Latest results (December 2, round 3: SFT, 142 held-out val prompts)

![scorecard](results/eval_val/charts_round3/1_scorecard.png)

| | Base Llama | DPO mixed (round 2) | **SFT** | SFT + DPO | Elon's real tweets |
|---|---|---|---|---|---|
| Sounds like Elon (style) | 0.34 | 0.63 | **0.78** | 0.90 | 0.76 |
| Content match to the real tweet | 0.73 | 0.65 | **0.79** | 0.72 | 1.00 |
| Says the same thing (NLI) | 0.45 | 0.43 | **0.67** | 0.54 | 0.98 |
| Hashtags / "!" / emoji | 26% / 39% / 0% | 29% / 54% / 1% | **0% / 13% / 0%** | 0% / 32% / 48% | 2% / 16% / 6% |

- **SFT is the best Musk model.** Multitask SFT on his tweets (Lemkin's X instruction) and 883 interview answers:
  it sounds as much like him as his real tweets, has the best content match of any model, and its habits match his.
  No copying (6+ word overlap with a training tweet in 1% of posts, vs 6% for his own held-out tweets).
- **SFT + DPO overshoots** into a caricature (emoji in 48% of posts, more contradictions), so its 0.90 is not
  "more Elon than Elon". DPO needs a gentler setting on top of SFT (as in Kevin's Lemkin pass 2).
- Data added for round 3: 14 interviews (Lex Fridman, TED, DealBook, BBC, ...; Elon's turns only, 1,910 Q&A pairs)
  and 7 long-form Tesla blog posts he wrote. The texts stay off GitHub (copyright); manifests are in `data/manifests/`.

Write-up: [round 3 (SFT)](reports/RESULTS_ROUND3_SFT.md).

## Round 2 results (December 1, DPO only)

| | Base Llama | DPO pilot (101 pairs) | DPO full (530) | **DPO mixed (1,124)** | Elon's real tweets |
|---|---|---|---|---|---|
| Sounds like Elon (style) | 0.34 | 0.49 | 0.55 | **0.63** | 0.76 |
| Content match to the real tweet | 0.73 | 0.71 | 0.67 | 0.65 | 1.00 |
| Copied a training tweet | 0 | 0 | 0 | 0 | - |

- **DPO mixed is the best so far.** It closes about 69% of the style gap between the base model and the real
  tweets, and the gain over base is significant (+0.29, 95% CI +0.23 to +0.35).
- **Known problems:** it overuses hype (ALL CAPS words in 40% of posts vs 2% for Elon, "!" 54% vs 16%), and it
  matches the content a bit less well than the base model.
- **Scorer fix:** the first scores (mixed 0.78) were inflated because the models copied Elon's curly quote marks.
  The evaluator now treats curly and straight quotes as the same (v2), and every number above uses v2.

Full write-ups: [round 1 (pilot)](reports/RESULTS_ROUND1_PILOT.md), [round 2 (full + mixed)](reports/RESULTS_ROUND2_FULL_AND_MIXED.md),
[round 3 (SFT)](reports/RESULTS_ROUND3_SFT.md), [data audit](reports/AUDIT_REPORT.md), [pilot data report](reports/PILOT_REPORT.md).

**Use the trained model:** see [handoff/README.md](handoff/README.md). The SFT adapter (best) and the DPO mixed
adapter are in Git LFS (`git lfs pull`), and one command writes posts or interview answers with them.

## What is in this folder

| Folder | What |
|---|---|
| `data/` | DPO training files (pilot 101, full 530, mixed 1,124), val test prompts, `manifests/` (split of every tweet id, no tweet text) |
| `handoff/` | **The trained models** (SFT = best, and DPO mixed; Git LFS) and `generate.py` to use them |
| `scripts/` | `train_sft.py` (SFT step), `train_dpo_on_sft.py` (DPO with the SFT model as reference), `train_dpo.py` (DPO from plain Llama), `generate_eval_outputs.py` (run a model on the test prompts). The SFT and DPO-on-SFT scripts save checkpoints and resume. |
| `pipeline/` | How the training data was made: audit and label tweets, frozen splits, Colab prompts, automated QA, length balancing, mixed file; `parse_interviews.py` (Elon-only turns), `parse_longform.py`, `split_interviews.py` (split by whole interview), `build_sft_data.py` (multitask SFT file) |
| `notebooks/` | `07_musk_dpo_pilot.ipynb` (Colab: makes neutral briefs and rewrites with the base model, plus judge checks), `08_musk_eval.ipynb` (Colab: generate, score, charts) |
| `evaluator/` | The Musk evaluator: style classifier, content checks (similarity + NLI), gates, paired statistics, charts |
| `results/` | `eval_val/` (every model's outputs, per-output scores, summary, charts), `training/` (each run's manifest and loss log), `data_qc/` (data quality reports) |
| `reports/` | Written results and data reports |

**Not on GitHub, on purpose:** the raw Kaggle tweet dump (unclear license), the real tweets behind the test
prompts (so the test stays fair), the test / chrono_test prompts (kept sealed until the final comparison), the
evaluator's trained weights (trained partly on teammate data that is not public; ask Vrushabh for the Drive bundle
`musk_eval_bundle.zip`), the interview transcripts, long-form posts and the SFT data file built from them
(copyright; manifests with ids, titles, hashes and word counts are in `data/manifests/`), and the pilot, full and
SFT+DPO adapters (on Drive).

The steps below are how to train and test a model yourself.

---

Everything you need to train the Elon Musk DPO model and test it:

| File | What it is | What you do with it |
|---|---|---|
| `data/dpo_full_brief_paraphrase_lenbal.jsonl` | **New: full training set**, 530 pairs | Train DPO on it (see "Full training set" below) |
| `data/dpo_full_brief_mixed.jsonl` | **New: full set + mixed negatives**, 1,124 pairs | Second run, to compare |
| `data/dpo_pilot_brief_paraphrase_lenbal.jsonl` | Pilot training data: 101 pairs (already trained) | Kept for reference |
| `data/eval_prompts_val.jsonl` | **Test prompts**: 142 briefs the model has never seen | Run your models on them |
| `scripts/train_dpo.py` | Trains the DPO adapter on the training data | Run it once to get your DPO adapter |
| `scripts/generate_eval_outputs.py` | Runs a model on the test prompts | Use it for the base model and your DPO model |

## What is in the training file

One pair per line:

- `prompt`: what to write, for example *"Write a post announcing that ... Make it a single social media post of
  about 17 words."*
- `chosen`: Elon's real tweet (the answer we want the model to prefer)
- `rejected`: the same content written in a plain, neutral style (the answer we want it to prefer less)

Both answers say the same thing, so DPO can only learn the difference in **style**: how Elon writes. The other
fields (`qa`, `tweet_meta`, ...) are quality-check notes; you can ignore them.

## Step by step (Google Colab, GPU)

### 1. Get the files

```python
from google.colab import drive; drive.mount('/content/drive')
!git clone --depth 1 -b vb-musk-dpo-data https://github.com/andreahcruz/PersonaCloningGen.git
%cd PersonaCloningGen
!pip install -q "transformers>=4.51,<5" "trl==0.19.1" bitsandbytes accelerate peft datasets
```

Keep `trl==0.19.1`: `train_dpo.py` was tested with it, and newer TRL releases change the trainer API.

### 2. Train DPO

```python
!python musk_dpo/scripts/train_dpo.py --out /content/drive/MyDrive/musk_dpo_adapter
```

The script starts from **plain Llama 3.1 8B Instruct** (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, same
revision as `generate_eval_outputs.py`) with a new QLoRA adapter. It **does not** start from the Lemkin adapter.
It uses the `prompt`, `chosen` and `rejected` fields, wrapped in the Llama 3.1 chat template so training matches
how `generate_eval_outputs.py` prompts the model.

Default settings: `beta=0.1`, learning rate `1e-5`, 3 epochs, batch 1 with 8 gradient-accumulation steps, LoRA
rank 16 (alpha 32) on all attention and MLP projections, seed 3407. Change them with flags, for example
`--lr 5e-6 --epochs 1`; see `python musk_dpo/scripts/train_dpo.py --help`.

The adapter folder also gets `run_manifest.json` (training-data hash, git commit, settings, package versions,
GPU) and `train_log.json` (loss and rewards per step). Keep both with the output files.

When it finishes, it prints the last logged step. `rewards/accuracies` above 0.5 and `rewards/margins` above 0
mean the model has started to prefer Elon's tweet over the plain version on the training pairs. This only checks
training; the test prompts in step 3 are the real check.

101 pairs is a **pilot**: it shows that training works and moves in the right direction. A bigger set (about 500
pairs) can come next.

### 3. Run both models on the test prompts

Base model (no adapter):

```python
!python musk_dpo/scripts/generate_eval_outputs.py --prompts musk_dpo/data/eval_prompts_val.jsonl --out musk_dpo/outputs/out_base.jsonl
```

Your DPO model (same command plus your adapter folder):

```python
!python musk_dpo/scripts/generate_eval_outputs.py --prompts musk_dpo/data/eval_prompts_val.jsonl --adapter /content/drive/MyDrive/musk_dpo_adapter --out musk_dpo/outputs/out_dpo.jsonl
```

Each run takes about 10 to 20 minutes on a T4. If Colab disconnects, run the same command again and it continues
where it stopped.

### 4. Send the two output files back

Either push `musk_dpo/outputs/out_base.jsonl` and `musk_dpo/outputs/out_dpo.jsonl` to this branch, or send them
to Vrushabh. He scores them with the Musk evaluator: does it sound like Elon, does it keep the content, and does it
avoid copying his training tweets. You get charts and a base-vs-DPO comparison.

## Full training set (December 1)

The pilot worked: on the 142 test prompts the DPO model sounded more like Elon than the base model
(0.44 vs 0.30, real tweets 0.79), without copying his tweets. But it also picked up habits Elon doesn't have,
like hashtags (41% of posts vs 2% for Elon) and exclamation marks. So the next round has two changes.

**More data.** The same pipeline was run on all 1,526 usable training tweets. After the same quality checks and
length balancing, that gives 530 pairs (the 101 pilot pairs are included). Rejected answers are about the same
length as Elon's tweets (mean ratio 1.05), so the model can't win just by writing shorter.

**Mixed negatives.** `dpo_full_brief_mixed.jsonl` has the 530 pairs plus 594 pairs where the rejected answer is
the base model's own post for the same brief. Those carry the generic social-media voice (hashtags in 8% vs 1%
for Elon), so DPO also learns "don't sound like a generic AI post".

Fewer epochs: the pilot reached 100% training reward accuracy at step 9 of 39, so it was overfitting.

Train both (about 15 to 20 minutes each on an L4):

```python
!python musk_dpo/scripts/train_dpo.py --data musk_dpo/data/dpo_full_brief_paraphrase_lenbal.jsonl --epochs 2 --out /content/drive/MyDrive/musk_dpo_full_adapter
!python musk_dpo/scripts/train_dpo.py --data musk_dpo/data/dpo_full_brief_mixed.jsonl --epochs 1 --out /content/drive/MyDrive/musk_dpo_mixed_adapter
```

Both runs take about the same number of training steps (about 130 to 140), so the comparison is fair. Then test
both on the same 142 val prompts with notebook 08 (or step 3 above with each `--adapter`).

## Rules

- Train only on the training file. The test prompts are for testing only.
- The real tweets behind the test prompts are kept off GitHub on purpose, so the test stays fair.
- Everything the model generates is synthetic. Do not post it as if Elon wrote it.
