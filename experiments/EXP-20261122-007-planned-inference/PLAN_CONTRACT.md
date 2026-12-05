# Plan contract

Written before any plan or draft in this directory.

Hypothesis: the content-derived adapter may need a detailed inference instruction. This pilot does not repeat reverse-instruction training and does not claim the LongForm or Panza procedure was reproduced at inference.

Panel: the 24 `development` / `p0` rows in `experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl`, in file order. Confirmation rows are not read. Article bodies, the 32-topic final test, and the article-derived training instructions are not read by the planner.

The planner is the local 4-bit Llama 3.1 8B Instruct snapshot, with no adapter. Decoding is greedy and capped at 256 new tokens. The user message is only:

```
Title: {title}

Write a content plan for a blog post with this title. Use only the title. Do not change the subject.

Include the central claim suggested by the title, three supporting points, the audience, and the writing task.
Reply with the plan only. Do not write the blog post.
```

A plan is valid when it has 40 to 220 words and at least half of the title’s content words appear in it. Content words are alphabetic tokens longer than three characters, excluding a fixed stop list in `config/plan.py`. A plan that misses that overlap is recorded as topic drift. Invalid plans are not rewritten.

Arms B, C, and D receive the same plan inside this fixed instruction:

```
Write a blog post in the style of Jason Lemkin that follows this plan and stays on its title.

Title: {title}

Plan:
{plan}
```

Arm A is the existing checkpoint-250 development draft from `EXP-20261122-005`, copied only when the title prompt, seed, and adapter hash match. It is not regenerated. The title-prompt drafts of the two continuation adapters are copied the same way, for the instruction-type contrast only.

Decoding for new drafts matches checkpoint 250: temperature 0.7, top_p 0.9, repetition penalty 1.15, 2008 new tokens, window 8192, and the topic seed. Qualitative reading is limited to file-order indexes 0, 8, and 16.
