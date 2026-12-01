# Musk DPO: training data and test prompts

Everything you need to train the Elon Musk DPO model and test it. Four files:

| File | What it is | What you do with it |
|---|---|---|
| `data/dpo_pilot_brief_paraphrase_lenbal.jsonl` | **Training data**: 101 DPO pairs | Train DPO on it |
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

## Rules

- Train only on the training file. The test prompts are for testing only.
- The real tweets behind the test prompts are kept off GitHub on purpose, so the test stays fair.
- Everything the model generates is synthetic. Do not post it as if Elon wrote it.
