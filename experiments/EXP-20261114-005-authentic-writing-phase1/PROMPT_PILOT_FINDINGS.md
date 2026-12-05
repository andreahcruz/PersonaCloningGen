# Prompt pilot findings

Date: 2026-11-14. Checkpoint 250, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, retrieval off. `generate.py` was not edited. `october-2026.v1` was not changed and was not applied as a replacement score. Generations are in `raw/prompt_pilot_generations.jsonl`. The item list is `raw/prompt_pilot_items.json`.

Command:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/run_prompt_pilot.py
```

Decoding matches the architecture panel: temperature 0.7, top-p 0.9, repetition penalty 1.15, seed 42 at the start of every cell. Ceilings are the production defaults from the length analysis: blog 2,008, LinkedIn 551, X 91. The model was loaded at `max_seq_length` 4,096 so those ceilings fit. The panel’s 2,048 window was not used, because a 2,008-token blog plus the format block does not fit in it. No prompt was truncated.

## What “36 items” meant

`PROMPT_CONTRACT.md` asks for 12 blog titles, 12 LinkedIn topics, and 12 X topics, three arms, and also “36 items.” Twelve topics in each of three formats, crossed with three arms, is 108 generations. This review asked for a reading on all three formats inside the named 36-item pilot, and it asked for development prompts rather than the frozen 30-topic benchmark.

The run is therefore 4 topics per format times 3 arms, 36 generations:

| Arm | User text |
|---|---|
| `training` | `Write a {blog post, LinkedIn post, X post} in the style of Jason Lemkin about: {topic}` |
| `contract` | `Write a complete {blog post, LinkedIn post, X post} in the style of Jason Lemkin about: {topic}.` |
| `format_profile` | The contract line, then the existing block from `formats/format_specs.yaml` via `generate.format_spec_to_prompt`. No persona essay. |

Blog topics are four admitted validation titles, seed 42, excluding any title that equals a gold-eval topic. They are not the 30-topic benchmark. Social topics are four X and four LinkedIn strings the v1 audit had already marked training-suitable (`x-056`, `x-085`, `x-094`, `x-009`, `linkedin-043`, `linkedin-021`, `linkedin-079`, `linkedin-015`). Those labels are development prompts. They are not approved training instructions. The social arms still confound wording with topics the adapter never trained on. Only the blog arm changes a single word, “complete,” on a title-shaped topic of the kind checkpoint 250 saw.

One contract prompt doubled a period because the title already ended with one: “Seek Them Out..” That cell is `contract-blog-01`.

## How the drafts were scored

Stop reason, token count, and `early_eos` use `host_finetune.generation_diagnostics.stop_metadata`. Sentence-final uses `completion_gate`. The October length gate uses `format_gate` and its current bands: blog 40–1,200 words, LinkedIn 15–500, X 3–280. Topic overlap uses `requirement_coverage` brief alignment, which is token overlap with the topic string. The legacy structure checklist uses `format_score` against the existing spec. None of those functions were edited.

`early_eos` means an end-of-turn before half the ceiling. On a 2,008-token blog ceiling, half is 1,004 tokens. An authentic-length article trips that flag. It is not, by itself, a short or unfinished blog. The useful blog reading is the word count against the authentic interquartile range, 325–865, and whether the draft ended on a sentence.

Brief alignment is weak on long titles, because the model echoes them, and weak on short social topics, because a missing keyword drives it to zero. The notes below also come from reading the 36 drafts.

## Length and stopping

Authentic interquartile ranges, from the length analysis: blog 325–865 words, LinkedIn 69–219, X 17–34.

| Arm | Format | Median words | Inside that range | End of turn | Hit the ceiling | Sentence-final |
|---|---|---:|---:|---:|---:|---:|
| training | blog | 817 | 2/4 | 4/4 | 0/4 | 3/4 |
| contract | blog | 615 | 3/4 | 4/4 | 0/4 | 3/4 |
| format profile | blog | 1,565 | 0/4 | 1/4 | 3/4 | 1/4 |
| training | LinkedIn | 427 | 2/4 | 2/4 | 2/4 | 1/4 |
| contract | LinkedIn | 241 | 1/4 | 3/4 | 1/4 | 2/4 |
| format profile | LinkedIn | 424 | 2/4 | 3/4 | 1/4 | 3/4 |
| training | X | 72 | 0/4 | 2/4 | 2/4 | 1/4 |
| contract | X | 75 | 0/4 | 1/4 | 3/4 | 1/4 |
| format profile | X | 74 | 0/4 | 0/4 | 4/4 | 0/4 |

Word ranges: blogs 137–1,010 without the format block, and 1,388–1,579 with it. LinkedIn 46–458. X 35–79.

The contract line does not make blogs a fixed length. The four contract blogs all stopped on their own, at 273, 400, 615, and 848 words. Two of those sit in the authentic interquartile range, one is just under it, and one is inside it only at the top. The training line also stopped on its own, at 137, 372, 817, and 1,010 words. Adding “complete” did not push any of these four blogs into the 2,008 ceiling. The format profile did. Three of four hit 2,008 tokens and none landed in the authentic interquartile range. The profile’s own 600–1,000 word target was not followed. Those four drafts also fail the October blog band, which stops at 1,200 words. The training and contract blogs all pass that band.

LinkedIn is not solved. The contract median, 241 words, is just above the authentic 75th percentile of 219, and one contract draft still hit 551 tokens at 458 words. Another stopped at 46 words. The training and format-profile medians, 427 and 424, are about twice the authentic 75th percentile. The format profile’s 120–220 word band is not what the model wrote. Two of the four format-profile drafts did end with a question, which is the profile’s call-to-action line. That is a structure change, not a length change.

X does not resemble the 22-word authentic median under any arm. Zero of twelve drafts fell in the 17–34 word interquartile range. The closest was 35 words, and it was not sentence-final. The 91-token ceiling is about 70 words, still roughly three times the median post, and the model uses that room. “Complete” made X slightly longer and more likely to hit the ceiling (3/4 versus 2/4). This is the trained length habit, measured against a ceiling that already covers 95 percent of authentic posts. It is not a budget that is too small.

## X single posts and the thread profile

`formats/format_specs.yaml` `x_thread` asks for 40–560 words and a numbered thread of 3–7 posts. That band starts above the authentic median of 22 words and describes a form the checkpoint-250 X targets are not. The October `format_gate` band for X is 3–280 words. All twelve X drafts pass it. That gate does not see a 70-word mini-post as a format failure. `format_score` against `x_thread` does: a draft inside 40–560 words with no thread markers scores 0.5, and that is what eleven of the twelve X drafts did.

Only the format-profile arm started a thread, and only on two of four topics (`Post 1/5`). Both were cut at 91 tokens, mid-sentence, before a second post. A 3–7 post thread does not fit in the single-post ceiling. The profile and the ceiling disagree. Single-post generation should not use `x_thread`. The training contract should not absorb it.

## Topic and obvious failures

Blog drafts stay on the title’s subject. They also invent different public-company episodes for the same title: the training draft of “Is SaaS Back?” uses Snowflake, Monday.com, Datadog, and Shopify; the contract draft uses Figma and Monday.com; the format-profile draft uses Zendesk, PagerDuty, and Freshworks IPOs. The prompt did not stop that. Brief alignment is high on blogs because the title is echoed. It is not a factual check.

LinkedIn openings still start “So I had my first meeting…” on the human-in-the-loop and build-versus-buy topics, under both the training line and the contract line. The wording change does not remove that habit. The CRO prompt is answered as a general “when to fire a VP” post. The words “CRO” do not appear, and brief alignment is 0.0 on the training and contract cells. Raising prices stays on the subject in all three arms. The contract version is only 46 words and stops cleanly. The format-profile version adds a pricing question at the end.

X topic misses that a reader can see without a new rubric:

- Scheduled-maintenance, contract arm: the draft switches to silent credit-card renewals.
- Experienced board members, training arm: the draft is a hiring-a-VP quotation and does not discuss a board.
- Snowflake, all three arms: the drafts invent a call with Frank Slootman or a CRO meeting, and the format-profile draft adds an $800 million ARR figure. The subject is adjacent. The scene is not in the prompt.

Two format-profile X drafts label themselves `Post 1/5` and then stop mid-sentence. That is the obvious format violation. No arm produced a finished 3–7 post thread.

## What this supports

The contract line is safe to keep as the training and inference sentence for blogs. On these four validation titles it asked for a finished article and the model stopped, at varied lengths, without the 2,008 ceiling. It did not make the length reliable, and n=4 is too small to claim it fixed completion.

It is not a fix for X or LinkedIn length. The same adapter, at ceilings that already cover the authentic upper tail, still writes short-form drafts several times longer than the authentic median. The format profile makes that worse for blogs and asks X for a thread the single-post ceiling cannot hold.

Do not add the format profile, a word quota, or the thread spec to the training prompt. `EXP-20261112-002` already showed a length sentence failing on two articles. This pilot shows the existing format block pushing blogs into the ceiling. Persona text was not in the pilot. Retrieval was off.

Score checkpoint 250 on the frozen benchmark with its original one-line instructions. Do not add these 36 cells to that table.
