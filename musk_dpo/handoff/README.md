# Musk DPO handoff: the best Musk model so far

**DPO mixed** (trained December 1): a rank-16 LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` at revision
`f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. It starts from plain Llama (no SFT, no Lemkin adapter) and was trained
with DPO on 1,124 pairs for 1 epoch: Elon's real tweet is "chosen"; a neutral rewrite (530 pairs) or the base
model's own post (594 pairs) is "rejected". beta 0.1, learning rate 1e-5.

On 142 held-out val prompts (Musk evaluator v2), "sounds like Elon" went from 0.34 (base) to **0.63** (real tweets
0.76), with no copied training tweets. Details: [round 2 report](../reports/RESULTS_ROUND2_FULL_AND_MIXED.md).

## Use it

Needs a CUDA GPU (Colab T4 is enough). The adapter is in Git LFS.

```bash
git lfs install
git fetch origin vb-musk-dpo-data
git checkout vb-musk-dpo-data
git lfs pull
pip install -r musk_dpo/handoff/requirements.txt
python musk_dpo/handoff/generate.py --brief "announcing that the next Starship flight is in about two weeks" --words 15 --n 3
```

In Colab, put `!` in front of each line, and use `%cd PersonaCloningGen` after cloning.

- `--brief`: what the post should say (a description, not a question). The script turns it into the training
  prompt: "Write a post *brief*. Make it a single social media post of about *N* words."
- `--words`: target length (Elon's median is about 18).
- `--n`: how many versions. `--base`: run plain Llama instead, to compare.

To use it in your own code, load the base model first, then attach the adapter (this is what `generate.py` does
through `scripts/generate_eval_outputs.py`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
base = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"; rev = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
tok = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForCausalLM.from_pretrained(base, revision=rev, device_map="auto",
                                             quantization_config=BitsAndBytesConfig(load_in_4bit=True))
model = PeftModel.from_pretrained(model, "musk_dpo/handoff/dpo-mixed/adapter").eval()
```

Decoding used in every evaluation: temperature 0.7, top-p 0.9, up to 120 new tokens, Llama 3.1 chat template, one
user turn, no system message.

## Files

| File | What |
|---|---|
| `dpo-mixed/adapter/` | `adapter_model.safetensors` (168 MB, Git LFS) and `adapter_config.json`. Do not edit: `generate.py` checks their hash |
| `dpo-mixed/IDENTITY.json` | Hashes, training data hash, settings, versions, val scores, known issues |
| `generate.py` | One command to write posts with the adapter |
| `requirements.txt` | Packages |

## Known issues

- **Hype tone:** ALL CAPS words in 40% of val posts (Elon 2%), "!" in 54% (Elon 16%), hashtags in 29% (Elon 2%).
- **Content:** a bit less faithful to the brief than the base model (similarity 0.65 vs 0.73); now and then it adds
  a detail.
- **Task:** trained for "brief to tweet". It was not trained to answer interview questions; test it before using it
  that way in the UI.
- Most posts open with a lone curly quote mark; `generate.py` removes it.

Everything it writes is synthetic. Never post it as something Elon Musk wrote.
