# Format readiness

The checkpoint-250 training file visited LinkedIn 300 times and X 700 times. Both used one generic instruction each: “a SaaS founder takeaway” and “a sharp SaaS observation.” Those visits do not validate topic-specific social writing. This audit did not change the format evaluators.

## What was checked

The production smoke passed format, topic, and token cap through `GenerationRequest` and saved the instruction with the output.

| Format | Prompt that was sent | Cap that was applied | Output | Ready to demonstrate |
|---|---|---:|---|---|
| Blog | `Write a blog post in the style of Jason Lemkin about: {topic}` | 2008 production, and a separate 768 October run | Four articles stopped on EOS under 2008. Three are sentence-final. | Yes, as the selected research demo. October evaluation settings stay available and were not overwritten. |
| LinkedIn | `Write a LinkedIn post in the style of Jason Lemkin about: {topic}` | 551 | 135 tokens, EOS, hashtags, not sentence-final. Status `scored_completion_not_validated`. | The path can show a short post. It is not a validated topic-specific LinkedIn model. |
| X | `Write an X post in the style of Jason Lemkin about: {topic}` | 160, the October cap and the production cap are the same | 160 tokens, stopped for length, cut mid-sentence. Status `scored_length_not_validated`. | The path can show a draft. The draft was truncated by the cap. Topic-specific X writing was not validated. |
| YouTube script | No checkpoint-250 medium | — | The checkpoint backend raises `DemoError`. | Ollama only. |

The YAML format key for X is `x_thread`, while the one-line prompt says “X post.” That mismatch was not given a new score. The smoke used the one-line prompt.

## How to talk about the formats

A demonstration can generate a blog from a new title on checkpoint 250 and can switch to the Ollama path for comparison. LinkedIn and X can be generated from the same adapter so a viewer can see the format string and the cap. The honest limit is the training mixture: the model saw generic social instructions, and this run did not score those drafts with a new metric or with the frozen blog test.
