# Failed adaptation audit

Pass 2's directory hash was rechecked and is still `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. This audit does not treat the rejected checkpoints as proof that every context-training idea fails. It records what those runs actually supervised.

## What each category contained

| Category | Unique examples | Families | Supervised tokens | What it demonstrated |
|---|---:|---:|---:|---|
| Historical preservation | 1,360 | 1,268 | 317,000 | The old instruction and the authentic post. No supplied fact had to appear in the answer. |
| Topic labels | 356 | 338 | 49,252 | A closed-vocabulary subject on an authentic social post. The label was counted from the target. |
| Optional format note | 200 | 199 | 25,074 | A system line that says not to quote it and to stop. The target does not use the line. |
| Synthetic figures | 12 prompts, 6 unique answers | none | 304 | One sentence naming an invented company's ARR. |

No authentic row required a fact in the prompt to be copied into the answer. No row trained the use of a documented author position as supplied context. No row mixed a relevant fact with a distractor. The optional note can at most teach "a system line may be ignored." It does not teach length, medium, or facts.

The 2,048-token ceiling dropped 283 blogs and 87 continuations before sampling. The 120 blogs that remained are the ones that already fit, so the blog slice is the short tail of the train blogs. Median preservation answer length in the file is 71 tokens because the social rows dominate the count. The 120 blogs still account for 113,546 of the preservation tokens.

## What the optimizer actually saw

Loss was the mean over supervised tokens inside each example, then divided by four before the backward pass. A short post therefore had the same example weight as a long blog. It was not a token-weighted loss across the batch. End-of-turn id 128009 was appended and matches the tokenizer EOS. The prompt was masked so the first supervised target is the first answer token. That masking is the usual causal shift.

The 200-step authentic order visited 800 examples: 300 preservation, 300 topic, 200 optional-format. The first 300 preservation rows are 120 blogs, 160 openings, and 20 historical social posts. Continuations were not in that window. Historical X and LinkedIn placeholders were almost absent, while topic and format rows were 500 of the 800 visits.

The preservation probe's 160 visits stayed inside the preservation list, so they were mostly those short blogs and openings. The synthetic probe's 160 visits were 40 of each category. The 40 synthetic visits are about three passes over the same 12 prompts. Six of the twelve share an answer with the other medium, so the target text has six unique sentences, all of the form "{company} is at ${n} million ARR."

## Comparison with pass 2's own training

Pass 2's chosen-side token counts were about 2.03 million for complete blogs, 0.60 million for continuations, 0.23 million for openings, 0.03 million for X, and 0.08 million for LinkedIn. The failed SFT run exposed 120 blog examples once. That is a different objective, a different mixture, and a much smaller long-form exposure. The blog-style regression on the 200-step mixture lines up with a visit list that was mostly short social rows and short fitting blogs. The 40-step preservation probe, which stayed on those blogs and openings, did not show the same mean regression. Step count and mixture both changed, so this is a coincidence of the schedule with the failure, not a demonstrated cause.

## Memory

After each authentic step, nvidia-smi used memory peaked at 15,918 MiB of 16,303, and the script's shared figure stayed 0. PyTorch's reserved high-water mark was 23,418 MiB. The shared figure was sampled after the step, not at the allocator's peak. A reliable peak shared-memory reading is not available. The single 2,003-token update earlier in the same campaign used 13,181 MiB.

## What this does not show

The run did not test required-fact supervision beyond twelve narrow templates, and those templates were seen only about three times. Rejecting the checkpoints does not measure a varied factual curriculum.
