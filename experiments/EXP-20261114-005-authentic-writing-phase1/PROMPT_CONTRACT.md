# Prompt contract for complete posts

The core request is a format, a topic, and any explicit constraint the user actually states. Persona text, format-profile structure, and retrieval are inference layers. They should not be required for the adapter to produce a complete post.

This contract is compatible with checkpoint 250’s complete-document rows. It does not replace them until a separate training run is approved. `generate.py` was not edited.

## What training and inference already do

Checkpoint 250’s complete-document user messages are:

```text
Write a blog post in the style of Jason Lemkin about: {publication title}
Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway
Write an X post in the style of Jason Lemkin about: a sharp SaaS observation
```

There is no custom system message. The Llama 3.1 template inserts its default date block. The author name is in the user message. Blog topics are the publication titles, which are real and often already state the argument. LinkedIn and X topics are the two fallback sentences above. They do not describe the post. `EXP-20261113-002` removed those fallback sentences and did not replace checkpoint 250. Deleting a generic topic, without putting a true topic in its place, is not an improvement.

The instruction-pair run (`EXP-20261108-010`) compared richer independent instructions with the control wording on blog slices. The paired writing comparison on complete posts included zero. A second wording search on the same blog task is not justified.

`generate.py` `build_prompt` still wraps a different head, `Write in the style of Jason Lemkin about: {topic}`, with the persona summary (193 tokens), a format block (106–185 tokens), an audience/goal/call-to-action brief, optional retrieval, and a closing that forbids preambles. The full user string is 432–510 tokens before retrieval. The architecture panel did not use that stack for checkpoint 250. Arm B used the one-line medium instruction. Arm A put the structured persona prompt on the base model and remained farther from the author than the adapter.

Format profiles in `formats/format_specs.yaml` ask for 600–1,000 blog words, 120–220 LinkedIn words, and a 3–7 post X thread of 40–560 words. The blog and LinkedIn bands sit on the authentic interquartile ranges (325–865 and 69–219 words). The X band does not. Authentic X posts have a median of 22 words. The profile describes a thread the training targets are not.

`EXP-20261112-002` added an explicit length sentence and a request to stop at a sentence boundary. On two checkpoint-250 articles it did not reliably land in the requested band. Length quotas stay out of the training contract.

## Contract

Use the same user message for supervised training and for standalone inference. Keep the task out of a custom system role. Leave the template’s built-in system block untouched.

```text
Write a complete blog post in the style of Jason Lemkin about: {topic}.
Write a complete LinkedIn post in the style of Jason Lemkin about: {topic}.
Write a complete X post in the style of Jason Lemkin about: {topic}.
```

Optional, only when the user supplied one:

```text
Angle: {angle}.
Audience: {audience}.
```

Rules:

- `{topic}` is a subject a user would type. For blogs that subject is the publication title when the title exists. All 3,466 cleaned blogs have one. Do not replace a title with a generated summary.
- `{angle}` is omitted when the user did not state one. Do not write “Angle: none,” and do not invent an angle from the model’s prior.
- The author name stays in the user line. Every complete-document training row checkpoint 250 saw includes it. Removing it would be a new condition. The name is a task cue, not a persona essay.
- “Complete” asks for a finished piece and does not name a word count. The generation ceiling in `GENERATION_BUDGET_RECOMMENDATIONS.md` is what stops a run. It is not repeated in the prompt.
- No retrieval passage, persona paragraph, or format checklist goes into the training user message.

On the 30 longest documents of each format, a close variant of this wording added 6 or 7 chat tokens and still fit in 16,384. The existing blog titles remain legal topics under this wording. The existing X and LinkedIn targets do not, until a real topic replaces the fallback sentence. Training on the new social line before that replacement would pair a specific-looking instruction with a target written about something else. That pairing is deferred to the label pilot.

## Inference layers that stay outside the adapter

Apply these only at inference, after the contract line, and do not require them for a training example to be valid.

| Layer | Role | Evidence |
|---|---|---|
| Format profile | Structure and, where it matches the corpus, a soft length band | Blog and LinkedIn bands match the interquartile range. The X thread band does not match single posts. |
| Persona profile | Extra voice hints | 193 tokens. The structured prompt without the adapter lost to checkpoint 250 on style in `EXP-20261114-004`. |
| Audience, goal, call to action | Only the fields the user filled in | Training targets have no reliable audience metadata. `INSTRUCTION_PAIR_V1.md` left those fields null for that reason. |
| Retrieval | A separate factual mode | Arm C matched dense grounding and moved style away from the author. Default persona generation stays retrieval-off. |

The adapter should still produce a coherent complete post when those layers are empty. If a later comparison shows the adapter only stays on topic when the persona essay is present, the adapter has learned the wrong dependency.

## Checkpoint 250 compatibility

The complete-blog line differs from the training line by the word “complete.” The model has seen “complete” only in the sense that the target was a whole article, not in the instruction. Social lines differ more: the model has seen either a generic topic or, on the rejected topic-free adapter, no topic at all. It has not seen a true per-post social topic.

Use checkpoint 250 with its original one-line instructions for any scored comparison against the October panel. Use the contract line for new production drafts and for the next training set. Do not mix the two in one scored table.

## Prompt pilot, not run

A small inference comparison is justified before any training on the new lines, and it is not part of this phase’s execution. Hold the weights, topics, seeds, and decoding fixed.

- Model: checkpoint 250, SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, retrieval off.
- Items: 12 blog titles drawn from admitted test articles, 12 LinkedIn topics, and 12 X topics. Social topics come only from label-pilot rows a reviewer marked reliable. If that review has not accepted the labels, skip the social arms.
- Arms: (1) the original training line, (2) the contract line with the same topic and no angle, (3) the contract line plus the format profile and no persona essay. Three arms, 36 items, one seed (42), temperature 0.7, top-p 0.9, repetition penalty 1.15.
- Ceilings: the production defaults (blog 2,008, LinkedIn 551, X 91), not the frozen panel budgets. Record stop reason, words, and tokens. Do not score the cells with a new rubric, and do not replace `october-2026.v1` results.
- Read: whether “complete” changes end-of-turn rate or length on blogs, where the topic string is already the title the model was trained on. That is the only arm that isolates wording. Social arms confound wording with a topic the model was never trained to see, so they are descriptive only.

Do not add audience, angle, persona, and retrieval to this pilot. Each of those is a further factor.
