# Next experiment

Do not start it in this session. Checkpoint 250 remains the comparison adapter, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

Preference pairs are too confounded to be the next training run. Of 24 title-matched articles, 1 passed the automated gates, 14 were questionable, and 9 were unsuitable. The failures are length, unfinished drafts, and numeric tokens that do not overlap. The drafts do not copy the articles. Preferring the original would still teach the article's facts and length. One automated pass, on `blog:591`, is not a human preference and is not a dataset.

Continued topic-to-document SFT is not the new experiment either. That is how checkpoint 250 was trained. Reordering the same 4,000 rows in `EXP-20261114-003` did not clear the task-adherence gate. The interval included zero.

## The run that is actually new

Train a fresh rank-16 QLoRA on the non-instruct Llama 3.1 8B base, on admitted train blog articles only, with no topic instruction and no social posts. One pass. Add that delta to the instruct weights, which is the StyleAdaptedLM merge, and score the merged model against checkpoint 250.

Do not apply the raw-text loss to the instruct checkpoint. That is the baseline StyleAdaptedLM reports as an instruction-following drop, an 18.55 percent drop for LLaMA on their PDF page 6. Do not resume checkpoint 250 for the style stage. Do not add third-person paraphrases, CharLoRA factors, or a DPO loss.

The first style stage stays on blogs because short-only supervised data is the long-context regression in the Llama 3 report, and because X and LinkedIn still have no trusted topics. Those posts can be used later as raw text. They are not part of this run. The pilot's 400-to-1,600-token band and sentence-final filter were for pair comparability under a 2,008-token generation ceiling. They are not a new training exclusion.

## How to judge it

Use `october-2026.v1` and the fixed-length style diagnostic unchanged. Retrieval off. Same frozen comparison suite used for checkpoint 250. No new rubric.

Keep checkpoint 250 unless task adherence does not worsen by an interval that excludes zero, style and perspective do not worsen by an interval that excludes zero, article length does not fall back to the short-article regime, and copy failures stay at zero. A merge that writes long articles and loses the ability to follow a topic has reproduced the failure the paper predicted. It is not a candidate.

## What has to be true before launch

The base checkpoint has to be the non-instruct pair of the instruct model this project trains. This checkout loads `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. This study did not find a local non-instruct base and did not download one. If that base is not available, stop. Do not replace the run with raw-text training on the instruct model.

Memory is unmeasured for the base load. The article run on the instruct model peaked at 15,623 MiB of 16,303. Budget that class and the existing RAM floor. One pass over the 1,642 admitted train blogs is an extrapolation from the measured ~700 tokens per second, on the order of an hour, not a new timing.

Guardrails stay the ones already in force: author style and perspective are the reason to look at the merge, and topic adherence, calibrated writing quality, completion, and copying are the reasons to reject it. Writing quality stays unscored unless the existing injection check passes.
