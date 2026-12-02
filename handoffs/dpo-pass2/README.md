# Multitask DPO pass 2

This is the persona adapter to use. It is multitask DPO pass 2, step 8000, selected on 2026-11-30 before joint fine-tuning started. The December 1 supervised runs were measured against this adapter and were not promoted over it.

The folder is a byte copy of the step-8000 adapter plus a loader. The training record stays in `EXP-20261128-001-dpo-cp250-multitask`. The adapter directory hash is `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

## What it is

A LoRA (rank 16, alpha 32) on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Training started from the earlier multitask SFT checkpoint 250 and ran sequence-summed DPO for 8,000 steps: 4,000 preference pairs, two passes, learning rate `5e-7`, beta `0.1`.

The pairs were 1,600 complete blogs, 800 blog openings, 600 blog continuations, 700 X posts, and 300 LinkedIn posts. Blog prompts varied by title. X used one shared prompt, and LinkedIn used one shared prompt.

## Why this run

On a 64-family blog panel, full-article style distance was lower for this adapter than for checkpoint 250. Lower means closer to the author.

| Adapter | Style distance |
|---|---|
| Checkpoint 250 (SFT) | 0.616 |
| Original 12-pair DPO | 0.583 |
| Full-blog DPO pass 1 | 0.585 |
| **Multitask DPO pass 2** | **0.566** |

Pass 2 minus checkpoint 250 was −0.050, with a 95% interval of [−0.075, −0.026]. The same comparison against the original 12-pair DPO was +0.017 [−0.005, +0.038] and includes zero, so this selection does not claim a proven win over that earlier DPO run. The perspective comparison against checkpoint 250 also includes zero.

Pass 3, trained for 4,000 more steps from this checkpoint, moved style and perspective the wrong way and was not kept.

## What it does not do

- It is a style adapter. It does not reliably keep figures you put in the prompt. When the only job is to repeat supplied numbers, the base model does that and this adapter does not.
- Retrieval, persona text, and format notes are off for an ordinary request. Adding them in the December tests moved blog drafts away from the author.
- Topic-conditioned X and LinkedIn prompts are the application prompts below. They were not the single prompt used in DPO training. Keep the output ceilings or X posts run long.
- The optimizer state is not in this package. This folder is for generation.

## What you need

1. This branch, with Git LFS installed so the weight file is the 168 MB adapter and not a pointer.
2. An NVIDIA GPU. The measured card was an RTX 5070 Ti with 16 GB. Stay inside a 4,096-token total sequence. A 6,144-token prefill reserved more memory than that card.
3. The CUDA build of PyTorch that matches the machine (`torch 2.10.0+cu128` on the training machine), then the pins in `requirements.txt`.
4. Hugging Face access to `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` at revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. The base weights are not in git. The Llama 3.1 license applies to that download.

```text
git lfs install
git fetch origin handoff/dpo-pass2
git checkout handoff/dpo-pass2
git lfs pull
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r handoffs/dpo-pass2/requirements.txt
python handoffs/dpo-pass2/generate.py --medium blog --title "Why SaaS founders misread net revenue retention"
```

X and LinkedIn:

```text
python handoffs/dpo-pass2/generate.py --medium x --title "outbound that does not sound like a sequence"
python handoffs/dpo-pass2/generate.py --medium linkedin --title "the first ten customers"
```

Pass `--seed` when you need the same draft again.

## How a request is built

One user turn. No system message. Decoding is temperature 0.7, top-p 0.9, repetition penalty 1.15.

| Medium | User text | New-token ceiling |
|---|---|---|
| Blog | `Write a blog post in the style of Jason Lemkin about: {title}` | room left inside 4,096 |
| X | `Write an X post in the style of Jason Lemkin about: {title}` | 256 |
| LinkedIn | `Write a LinkedIn post in the style of Jason Lemkin about: {title}` | 768 |

`generate.py` renders the chat template to text and then tokenizes that string with the tokenizer default. The template already starts with a beginning-of-sequence token, and the second call adds one again. That double beginning-of-sequence path is the path that was scored. Training log-probabilities used `add_special_tokens=False` on the same rendered prompt. Do not switch the generator to `apply_chat_template(..., tokenize=True)` if you want the measured behavior.

Load the base yourself, then attach `adapter/` with `PeftModel.from_pretrained`. `adapter/adapter_config.json` still contains the training machine's local snapshot path. `AutoPeftModel.from_pretrained` on this folder will look for that Windows path and fail. Leave the three files inside `adapter/` unchanged. The file named `adapter/README.md` is the export card from training and is part of the directory hash. This file is the one to read.

`IDENTITY.json` has the hashes, the pair counts, and the decoding contract.
