# LinkedIn behavior

LinkedIn is the medium that moves the pooled style distance. The full-text mean delta is +0.100. The first 100 words of the 15 pairs where both drafts reach 200 words move only +0.008. The large deltas are the short posts.

The eight largest positive deltas, expanded adapter minus checkpoint 250:

| Topic | Delta | Words, 250 to expanded | Stop, 250 to expanded | Sentence-final |
|---|---:|---|---|---|
| Atlassian learnings | +0.514 | 248 to 35 | length to eos | no to no |
| $8m ARR term sheet | +0.314 | 220 to 66 | length to eos | no to yes |
| Informatica | +0.310 | 236 to 60 | length to eos | no to no |
| AI buyer trust | +0.271 | 256 to 71 | length to eos | no to yes |
| DigitalOcean | +0.260 | 252 to 129 | length to eos | no to yes |
| 8-person startup and a CIO | +0.227 | 264 to 193 | length to eos | no to yes |
| Mark Roberge | +0.210 | 230 to 122 | eos to eos | yes to yes |
| Cowan paradox | +0.136 | 256 to 256 | length to length | no to no |

Checkpoint 250 writes a long LinkedIn essay and usually hits the 320-token ceiling mid-sentence. The expanded adapter often stops on EOS much earlier. The shortest stops read like captions: hashtags (`#SaaStr`), emoji, and a question that asks the reader for a secret or a comment. Examples of that shape are the Atlassian 35-word post, the Informatica post ending `#SaaStr.ai`, and the DigitalOcean post ending "What's your secret sauce...?"

Those short posts also change the factual frame of the topic. The Informatica draft says Informix and 1992. The CIO draft turns the social-contract topic into an $8M acquisition story. The DigitalOcean draft adds "$5B ARR" and "$18B+". This file does not score factual accuracy. It records that the posts which dominate the style delta are also the compressed ones.

The pairs that stay near 230–250 words, including Cowan, Figma, and "SaaS isn't dead," have small or negative deltas. Both arms then run into the token ceiling.

Recurring contrast with the longer checkpoint 250 drafts, which themselves are often unfinished:

- Checkpoint 250 opens with a claim and keeps adding numbered or sequential points until the ceiling.
- The expanded adapter opens with the same kind of claim, then closes with a hashtag, a link, or a reader question.
- Contractions are more frequent in the expanded LinkedIn drafts. Numbers per 100 words are less frequent.
- Advice cues and tradeoff cues are slightly less frequent. That is a small mean shift, not a label for every post.
- Generic encouragement appears in both arms. The expanded adapter puts it at the end of a short post ("the deals will come", "More patience"). Checkpoint 250 often does not reach an ending.

The inference prompt was the same one-line contract for both adapters. Synthetic topic labels in training are not identified by these pairs. LinkedIn training rows were already topic-specific for checkpoint 250. See `TRAINING_EXPOSURE_COMPARISON.md`.
