# Pass 2 and DPO step 735

Step 735 is not better than multitask DPO pass 2 in every respect. On the independent 30-prompt panel, step 735 finishes more drafts, and pass 2 is closer to the author on every medium. Only the X joint-success gap clears the confirmatory test. The route left in place is pass 2 for blogs and step 735 for X and LinkedIn. Neither adapter is installed.

"Joint 735" is a nickname for this 8B checkpoint. It was trained with DPO after an interleaved multitask supervised pass, so one adapter sees blogs, X, and LinkedIn. It is not one of the 3B joint adapters from the 96-run search.

## Which file is which

| Name | What it is | Where teammates get it |
|---|---|---|
| DPO pass 2 | Operational writer for conventional blogs, Dear SaaStr, openings, and continuations. Step 8000. | Git branch `handoff/dpo-pass2`, folder `handoffs/dpo-pass2/` |
| DPO step 735 | Unelected social candidate for X and LinkedIn. Step 735. | Git branch `handoff/dpo-step-735`, folder `handoffs/dpo-step-735/` |
| Base model | Figures-only writer. Not a persona writer. | Hugging Face `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Not in git. |

`handoff/dpo-step-735` is `handoff/dpo-pass2` plus the step 735 package. Merging that branch brings both adapters.

Hashes, checked against the three-file adapter directories:

| Adapter | Directory hash |
|---|---|
| Pass 2 | `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a` |
| Step 735 | `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43` |

Both are rank-16 LoRAs, alpha 32, on the same 4-bit Llama 3.1 8B Instruct base. The weight files are Git LFS. `git lfs pull` has to run or the loader will see a pointer instead of the 160 MB weights.

## How they were trained

Pass 2 started from multitask SFT checkpoint 250. It ran sequence-summed DPO for 8,000 steps on 4,000 pairs: 1,600 complete blogs, 800 blog openings, 600 blog continuations, 700 X posts, and 300 LinkedIn posts. Learning rate `5e-7`, beta `0.1`. Blog prompts varied by title. X used one shared prompt, and LinkedIn used one shared prompt. The training record is `EXP-20261128-001-dpo-cp250-multitask`.

Step 735 started from interleaved SFT step 3632 in `EXP-20261202-002-interleaved-sft`. That supervised pass visited the same 14,525 packed rows as the earlier coverage run, with topic, dense, realization, guided, and style rows still present in every fifth of the log. DPO then ran 735 packed rows from a file of 740 constructed pairs: 320 blog, 200 X, 180 LinkedIn, and 40 opening. Beta `0.1`, learning rate `5e-7`. The pairs are context-free. A later topic-preference update from this checkpoint was measured and was not kept.

## How a draft is generated

Both adapters use one user turn, no system message, temperature 0.7, top-p 0.9, repetition penalty 1.15, and a 4,096-token total budget. Ordinary requests do not add guidance, style examples, dense retrieval, LightRAG, or PersonaRAG. New-token ceilings are 256 for X, 768 for LinkedIn, and whatever room remains inside 4,096 for a blog.

The scored path renders the chat template to text and tokenizes that string with the tokenizer default, which adds a second beginning-of-sequence token. Do not switch the loader to `apply_chat_template(..., tokenize=True)` if the measured behavior is the one you want. Load the base, then attach `adapter/` with `PeftModel.from_pretrained`. `AutoPeftModel.from_pretrained` looks for a Windows path still stored in `adapter_config.json` and fails.

```text
git lfs install
git fetch origin handoff/dpo-step-735
git checkout handoff/dpo-step-735
git lfs pull
python handoffs/dpo-pass2/generate.py --medium blog --title "Why SaaS founders misread net revenue retention"
python handoffs/dpo-step-735/generate.py --medium x --title "outbound that does not sound like a sequence"
python handoffs/dpo-step-735/generate.py --medium linkedin --title "the first ten customers"
```

## Independent comparison

Panel `independent-20261203`, experiment EXP-20261203-001, no-context arms, 30 prompts each. Joint success means the draft finished, stayed inside the platform limit where one exists, and was coded as on the requested topic. Style distance is lower when the draft is closer to the author's train profile. These rows are not one combined rank. Topic codes are one agent-assisted reading, not human ratings.

| Medium | Model | Finished | Platform | Direct | Joint | Style, all drafts | Style, finished only |
|---|---|---:|---:|---:|---:|---:|---:|
| Blog | Base | 17/30 | 30/30 | 24/30 | 14/30 | 2.016 | 1.925 (n=17) |
| Blog | Pass 2 | 21/30 | 30/30 | 19/30 | 13/30 | 0.638 | 0.556 (n=21) |
| Blog | Step 735 | 22/30 | 30/30 | 24/30 | 19/30 | 0.682 | 0.667 (n=22) |
| X | Base | 0/30 | 0/30 | 28/30 | 0/30 | 0.350 | no finished drafts |
| X | Pass 2 | 13/30 | 16/30 | 19/30 | 7/30 | 0.531 | 0.581 (n=13) |
| X | Step 735 | 26/30 | 30/30 | 25/30 | 23/30 | 0.702 | 0.704 (n=26) |
| LinkedIn | Base | 3/30 | 30/30 | 29/30 | 3/30 | 0.723 | 0.707 (n=3) |
| LinkedIn | Pass 2 | 13/30 | 23/30 | 25/30 | 10/30 | 0.538 | 0.485 (n=13) |
| LinkedIn | Step 735 | 20/30 | 29/30 | 23/30 | 17/30 | 0.754 | 0.595 (n=20) |

Blogs have no character cap, so platform compliance is 30/30 for every model. Mean generation time was 124.2 seconds for a pass 2 blog and 51.5 seconds for a step 735 blog. X was 8.5 seconds against 1.8. LinkedIn was 39.0 seconds against 14.1.

What that table supports:

- Blogs: pass 2 is closer in style, on all drafts and on finished drafts. Step 735's joint count is 19/30 against 13/30. The paired test does not meet the confirmatory threshold (p = 0.180).
- X: step 735 is the large gap. Joint success is 23/30 against 7/30. The paired table was 17 prompts only step 735 and 1 only pass 2, exact p = 0.000145, inside the Bonferroni threshold of 0.0083. Step 735 stayed inside 280 characters on 30/30. Pass 2 did so on 16/30. Pass 2's X style number is closer, and many of those drafts are too long to use.
- LinkedIn: step 735's joint count is 17/30 against 10/30, and it stayed inside 3,000 characters on 29/30 against 23/30. The contrast with pass 2 has exact p = 0.118 and does not meet Bonferroni. Pass 2 is closer in style.

Pass 2 does not keep figures you put in the prompt. On the grounded check, the base model passed 5 of 7 and pass 2, the interleaved checkpoint, and step 735 passed 0 of 7. Grounded persona writing is not a supported use of either adapter.

## What stays off GitHub

The branches carry the two selected adapters, the loaders, and this note. They do not carry optimizer states, preference pairs, the interleaved SFT parent, intermediate DPO steps, retrieval indexes, or the base weights. Those are in the local package `private_handoff/dpo-step-735-offline.zip` on the training machine. Give that zip to a teammate directly. Do not add it to the remote.
