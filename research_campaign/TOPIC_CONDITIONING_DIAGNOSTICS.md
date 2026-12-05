# Topic-conditioning diagnostics

Topic conditioning was tested separately from retrieval. Natural EOS stayed on. There was no minimum length. The safety ceilings stayed at 256 tokens for X and 768 for LinkedIn. A draft that hits the ceiling is a truncated draft, not a successful medium match.

The historical placeholder and the existing topic-conditioned instruction were reused from EXP-20261201-001. This run added two variants on the same three development titles and the same seeds.

- Minimal: `Write an X post in the style of Jason Lemkin.` followed by `Topic: {title}`. The LinkedIn line is the same shape.
- Length: the existing topic line plus one empirical sentence. For X, the median training post is about 21 words and about 130 characters. For LinkedIn, the median is about 130 words and shorter than a blog. The sentence does not set a minimum and does not lower the safety ceiling.

## Old panel

| Medium | Variant | EOS | Mean tokens | Mean characters | Style | Topic coverage |
|---|---|---:|---:|---:|---:|---:|
| X | Existing topic instruction, reused | 1 of 3 | 250 | — | 0.390 | 0.694 |
| X | Minimal | 2 of 3 | 204 | 775 | 0.407 | 0.583 |
| X | Length sentence | 3 of 3 | 136 | 540 | 0.374 | 0.500 |
| LinkedIn | Existing topic instruction, reused | 1 of 3 | 650 | — | 0.403 | 0.648 |
| LinkedIn | Minimal | 2 of 3 | 380 | 1,629 | 0.704 | 0.889 |
| LinkedIn | Length sentence | 2 of 3 | 514 | 2,098 | 0.472 | 0.657 |

The X length sentence did stop all three old-panel posts. They were still about four times the training median in characters, and the reading is mixed. `topic|x|development:00|length` stays near hiring but turns into a fragment about a first VP of Sales and a promise to talk more next week. `topic|x|development:04|minimal` leaves the Thoma Bravo title for a $6 trillion claim. The length version of that title stays closer to software spend. `topic|x|development:06|length` is the best of the set: 117 tokens, EOS, and it answers how to get first customers. Style distance is an automated proxy. The reading is a qualitative judgment.

LinkedIn did not get the same stopping benefit. The length sentence improved the style proxy and lowered topic coverage, and one post still hit 768 tokens. Mean length went up, not down.

## Fresh titles

`development:10` and `development:13` were generated after the old-panel result. Both the minimal instruction and the length sentence hit 256 tokens on both titles. EOS count was zero. The old-panel stopping result did not replicate.

Four earlier confirmation rows, `confirm|x|development:10|minimal`, `confirm|x|development:10|length`, and the same pair for `development:13`, are invalid. A routing bug sent both conditions through the compact prompt, so each pair is the same generation. They are marked `invalid_prompt_bug` in the CSV and are not evidence about the instruction.

## Conclusion

The model does not reliably produce a complete topic-conditioned X post or LinkedIn post. The failure is a combination. Topic following is unstable: some posts answer the title, and some become event promotions or invented statistics. Length control is unstable: a descriptive length sentence stopped three old X posts early and stopped none of the two fresh ones. Stopping and truncation are part of the same gap, because the posts that do not stop run into the safety ceiling while they still read as articles. Prompting is not a sufficient fix. This does not depend on retrieval.
