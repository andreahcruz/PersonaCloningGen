# 128-pair standard DPO protocol

This is a separate scaling phase. The earlier four-run budget is exhausted and stays closed. Combined DPO plus SFT remains an archived result. Its supplementary SFT term is not used here. Length normalization and termination preferences are not used. The 1e-3 absolute gradient test and the 0.01 relative-L2 gate stay failed. The Qwen completion judge stays invalid. Checkpoint 250 stays the locked generator in `research_campaign/FINAL_CANDIDATE_LOCK.json`. That lock is not edited. The confirmation panel and `data/openai_ft/lemkin_gold_eval.jsonl` are not read.

## Dataset

Eligible pool: one titled admitted train blog per source family. Development and confirmation ids are exclusion keys only. The original 12 authentic-versus-base pairs are forced in, including `blog:2527` and `blog:2850`. Their lower-id siblings, `blog:2504` and `blog:2605`, are left out so each family appears once.

The other 116 families are drawn from the remaining 1,565 families. Sampling seed is 298128. Cells are format (title starts with "Dear SaaStr", or conventional) crossed with length tertiles and publication-date tertiles. Cutpoints are computed once on the 1,577 family representatives. Within a cell, order is SHA-256 of `298128:` plus the family id, not document-id order. Quotas use the largest-remainder method. The 116-seat quotas are capped by the same cells' 500-seat quotas, so the 128-pair set is a nested subset of a later 512-pair set and of the 1,577-family set. Those larger sets are ranked and not built.

The ledger topic field repeats the title. Tags are not a controlled vocabulary. Topic is recorded with coarse title keywords for the audit and is not a sampling stratum, because crossing it with the 18 cells would make sparse strata.

Development scores are not used to choose articles.

## Rejections

Prompt is `Write a blog post in the style of Jason Lemkin about: {title}`. Chosen text is the complete admitted article. Rejected text is an independent pinned-base Llama 3.1 8B Instruct generation. Existing base rejections are reused only when the instruction, snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, tokenizer chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, and 768-new-token cap match. Missing rows use that same configuration. The generation seed is `298128 + position` in the frozen 128-id order. A row that is empty, shorter than 40 words, lacking a letter, identical to its chosen article, or identical to another rejection is regenerated once with seed `298128 + position + 1000003`. A second failure stops the freeze. Factual equivalence is not required. October scores are not used to accept or reject a row.

## Training

Policy and frozen reference are checkpoint 250. Beta 0.1. AdamW, constant 5e-6, library defaults. LoRA from checkpoint 250, dropout 0. Ceiling 5,137. Chunks of 1,024. One pair per optimizer step. Two passes, 256 steps. Pass 1 is shuffled with `random.Random(298128)` and pass 2 with `random.Random(298129)`. The original 12 are not pinned to the front. Sequence length is the packed length up to the ceiling. A truncated completion does not keep an artificial end-of-turn token. Checkpoints at steps 32, 64, 128, 192, and 256. The run stops if shared GPU memory is above 0 or device memory reaches 16000 MiB.

## Decision rule for a later 512-pair run

This rule is fixed before development scoring. It is a descriptive gate, not a noninferiority test. Lower style and perspective are closer to the author.

Recommend a 512-pair experiment only if, at step 256 versus the matched 12-pair full-document adapter, at least one of full-article style or perspective has a mean paired difference of -0.05 or lower, the other primary metric has a mean paired difference below +0.05, and the step-128 difference on the improving metric is not +0.05 or higher. A mean inside the band, or an improving point estimate whose interval includes zero while the mean is above -0.05, declines the next run. A step-256 primary metric at +0.05 or worse declines it. Loss going to zero does not recommend scaling. Secondary metrics do not have to improve. No 512-pair run starts from this rule alone.
