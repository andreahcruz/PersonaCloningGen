# DPO step 735

This is the social candidate, not a replacement for multitask DPO pass 2. Pass 2 stays the operational writer for conventional blogs, Dear SaaStr, openings, and continuations. Step 735 is the unelected adapter for X and LinkedIn. Neither one is installed in the application.

The comparison, including where step 735 is ahead and where pass 2 is closer, is `PASS2_AND_STEP735.md`.

The folder is a byte copy of `experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735` plus a loader. The adapter directory hash is `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. The weight sha256 is `9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23`.

## What it is

A LoRA (rank 16, alpha 32) on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Training started from interleaved SFT step 3632 and ran DPO for 735 packed rows from 740 constructed pairs, learning rate `5e-7`, beta `0.1`. The pair file has 320 blogs, 200 X posts, 180 LinkedIn posts, and 40 openings. It is context-free and is not in git.

## What it does not do

- It does not win every comparison with pass 2. Pass 2 is closer in blog, X, and LinkedIn style. Step 735's confirmed advantage is X joint success, 23/30 against 7/30.
- It does not reliably keep figures you put in the prompt. The base model does that. This adapter does not.
- Retrieval, persona text, and format notes are off for an ordinary request.
- The optimizer, the preference pairs, and the SFT parent are not in this folder. Generation does not need them.

## What you need

1. Branch `handoff/dpo-step-735`, with Git LFS installed so the weight file is the adapter and not a pointer. This branch also contains `handoffs/dpo-pass2/`.
2. An NVIDIA GPU. The measured card was an RTX 5070 Ti with 16 GB. Stay inside a 4,096-token total sequence.
3. The CUDA build of PyTorch that matches the machine (`torch 2.10.0+cu128` on the training machine), then the pins in `requirements.txt`.
4. Hugging Face access to the base model at the revision above. The base weights are not in git. The Llama 3.1 license applies to that download.

```text
git lfs install
git fetch origin handoff/dpo-step-735
git checkout handoff/dpo-step-735
git lfs pull
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r handoffs/dpo-step-735/requirements.txt
python handoffs/dpo-step-735/generate.py --medium x --title "outbound that does not sound like a sequence"
```

LinkedIn and blog:

```text
python handoffs/dpo-step-735/generate.py --medium linkedin --title "the first ten customers"
python handoffs/dpo-step-735/generate.py --medium blog --title "Why SaaS founders misread net revenue retention"
```

For a conventional blog, the operational adapter is still pass 2:

```text
python handoffs/dpo-pass2/generate.py --medium blog --title "Why SaaS founders misread net revenue retention"
```

Pass `--seed` when you need the same draft again.

## How a request is built

One user turn. No system message. Decoding is temperature 0.7, top-p 0.9, repetition penalty 1.15.

| Medium | User text | New-token ceiling |
|---|---|---|
| Blog | `Write a blog post in the style of Jason Lemkin about: {title}` | room left inside 4,096 |
| X | `Write an X post in the style of Jason Lemkin about: {title}` | 256 |
| LinkedIn | `Write a LinkedIn post in the style of Jason Lemkin about: {title}` | 768 |

`generate.py` renders the chat template to text and then tokenizes that string with the tokenizer default. The template already starts with a beginning-of-sequence token, and the second call adds one again. That double beginning-of-sequence path is the path that was scored. Do not switch the generator to `apply_chat_template(..., tokenize=True)` if you want the measured behavior.

Load the base yourself, then attach `adapter/` with `PeftModel.from_pretrained`. `adapter/adapter_config.json` still contains the training machine's local snapshot path. `AutoPeftModel.from_pretrained` on this folder will look for that Windows path and fail. Leave the three files inside `adapter/` unchanged. The file named `adapter/README.md` is the export card from training and is part of the directory hash. This file is the one to read.

`IDENTITY.json` has the hashes and the decoding contract.
