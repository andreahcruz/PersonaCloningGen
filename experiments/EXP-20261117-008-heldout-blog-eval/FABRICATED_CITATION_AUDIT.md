# Fabricated citation audit

Citation strings were counted in the raw drafts. Nothing was stripped before scoring.

Every `t.co` URL, `pic.twitter.com` URL, and `@jasonlk` mention in a draft is absent from the article whose title was the prompt. They are fabricated relative to that source.

| | Checkpoint 250 Dear | All-blog Dear | Checkpoint 250 conventional | All-blog conventional |
| --- | ---: | ---: | ---: | ---: |
| Drafts with any tracked artifact | 6 | 6 | 7 | 3 |
| `t.co` strings | 2 | 1 | 3 | 3 |
| `pic.twitter.com` strings | 5 | 5 | 8 | 1 |
| `@jasonlk` | 2 | 0 | 2 | 0 |
| Dated signature lines | 2 | 3 | 3 | 2 |
| "Classic SaaStr" footer | 0 | 1 | 0 | 0 |
| Artifact strings missing from the source | 9 | 6 | 13 | 4 |

The paired rate of "any artifact" differs by −0.05 across all 80 prompts, interval [−0.163, 0.063]. The all-blog adapter is not worse than checkpoint 250 on this holdout. Both still invent citation-like lines.

The 40 authentic Dear SaaStr sources contain 3 `pic.twitter.com` strings and 4 dated lines. The 40 authentic conventional sources contain 8 `pic.twitter.com` strings, 2 `t.co` strings, 1 `@jasonlk`, and 3 dated lines. Those are real embeds in the references. The generated strings are not copies of them.
