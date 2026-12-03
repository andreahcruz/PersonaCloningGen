# Musk handoff: the trained Musk models

Two rank-16 LoRA adapters on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` at revision
`f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, both from plain Llama (no Lemkin adapter):

| Model | What | Val: sounds like Elon / content match |
|---|---|---|
| **`sft/` (best, December 2)** | Multitask SFT, 3,130 rows: X posts from a title (Lemkin's X instruction), X posts from a brief, and 883 interview question -> answer pairs. lr 2e-4, 1 epoch | **0.78 / 0.79** |
| `dpo-mixed/` (December 1) | DPO only, 1,124 pairs (Elon's tweet vs a neutral rewrite or the base model's post). beta 0.1, lr 1e-5 | 0.63 / 0.65 |

Base Llama: 0.34 / 0.73. Elon's real tweets: 0.76 / 1.00. Details: [round 3 report](../reports/RESULTS_ROUND3_SFT.md),
[round 2 report](../reports/RESULTS_ROUND2_FULL_AND_MIXED.md).

## Use it

Needs a CUDA GPU (Colab T4 is enough). The adapters are in Git LFS.

```bash
git lfs install
git fetch origin vb-musk-dpo-data
git checkout vb-musk-dpo-data
git lfs pull
pip install -r musk_dpo/handoff/requirements.txt
python musk_dpo/handoff/generate.py --title "Why Starship needs to be fully reusable" --n 3
python musk_dpo/handoff/generate.py --question "What is the biggest risk with AI in the next five years?"
```

In Colab, put `!` in front of each line, and use `%cd PersonaCloningGen` after cloning.

- `--title`: an X post about a topic, with the same instruction as the Lemkin handoff ("Write an X post in the style
  of Elon Musk about: *title*").
- `--question`: an interview answer ("Answer this interview question in the style of Elon Musk: *question*").
- `--brief` + `--words`: a post from a content description, the format of the val prompts.
- `--model dpo-mixed`: the older adapter. `--base`: plain Llama, to compare. `--n`: how many versions.

To use it in your own code, load the base model first, then attach the adapter (this is what `generate.py` does
through `scripts/generate_eval_outputs.py`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
base = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"; rev = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
tok = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForCausalLM.from_pretrained(base, revision=rev, device_map="auto",
                                             quantization_config=BitsAndBytesConfig(load_in_4bit=True))
model = PeftModel.from_pretrained(model, "musk_dpo/handoff/sft/adapter").eval()
```

Decoding used in every evaluation: temperature 0.7, top-p 0.9, up to 120 new tokens (300 for interview answers in
`generate.py`), Llama 3.1 chat template, one user turn, no system message.

## Files

| File | What |
|---|---|
| `sft/adapter/`, `dpo-mixed/adapter/` | `adapter_model.safetensors` (168 MB each, Git LFS) and `adapter_config.json`. Do not edit: `generate.py` checks their hash |
| `sft/IDENTITY.json`, `dpo-mixed/IDENTITY.json` | Hashes, training data hash, settings, versions, val scores, known issues |
| `generate.py` | One command to write X posts, interview answers or posts from a brief |
| `requirements.txt` | Packages |

## Known issues

**SFT (best):**
- Now and then it invents a detail, such as a number that is not in the brief. It contradicts the real tweet on 7%
  of val prompts (base 10%).
- Interview answers are trained on but not yet scored: the Musk evaluator is tweet-level.

**DPO mixed:**
- Hype tone: ALL CAPS words in 40% of val posts (Elon 2%), "!" in 54% (Elon 16%), hashtags in 29% (Elon 2%).
- Content a bit less faithful than the base model (similarity 0.65 vs 0.73).
- Trained for "brief to tweet" only. Most posts open with a lone curly quote mark; `generate.py` removes it.

Everything these models write is synthetic. Never post it as something Elon Musk wrote.
