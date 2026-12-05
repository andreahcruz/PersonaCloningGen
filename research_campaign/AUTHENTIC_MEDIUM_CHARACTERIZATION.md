# Authentic medium characterization

This census uses the cleaned source files and the executed multitask training file. It does not read the 376 reserved blog families or the consumed 64-title panel. Validation bodies were counted from split fields and were not used as style references.

Token counts use the pinned Llama 3.1 tokenizer, revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, without added special tokens. A candidate output ceiling is the smallest step on a fixed ladder that covers the token p95. It is not the maximum and it is not a platform character limit.

## Training prompts

X and LinkedIn each have one executed training instruction. The topic slot is a fixed placeholder, not the post's subject.

- train linkedin complete_short: 300 rows, `Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway`
- train x complete_short: 700 rows, `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`
- validation x validation: 7 rows, `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`

Unique train prompts: X 1, LinkedIn 1.

The DPO pair file repeats those same social prompts:

- linkedin: 300 rows, `Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway`
- x: 700 rows, `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`

Blog instructions are topic-conditioned. Stems in the execution file:

- train complete_article: 1600 rows, stem `Write a blog post in the style of Jason Lemkin`
- train continuation: 600 rows, stem `Continue this blog post in the style of Jason Lemkin`
- train opening: 800 rows, stem `Write only the opening section, in the style of Jason Lemkin, of a blog post`
- validation validation: 9 rows, stem `Write a blog post in the style of Jason Lemkin`

The application task for social posts asks for a requested topic. That is an experimental deviation from the historical control. The historical blog instruction already contains the title, so the blog control does not need that deviation.

Historical X control: `Write an X post in the style of Jason Lemkin about: a sharp SaaS observation`
Topic-conditioned X deviation: `Write an X post in the style of Jason Lemkin about: {topic}`
Historical LinkedIn control: `Write a LinkedIn post in the style of Jason Lemkin about: a SaaS founder takeaway`
Topic-conditioned LinkedIn deviation: `Write a LinkedIn post in the style of Jason Lemkin about: {topic}`
Historical blog control: `Write a blog post in the style of Jason Lemkin about: {title}`

## What the distributions say

Conventional blogs, Dear SaaStr posts, and other question-answer articles are separate. Openings and continuations are the supervised spans from the execution file, not a second scrape. X originals, replies, and reposts are separate. LinkedIn rows whose author field is not Jason Lemkin are reported apart from the training posts.

Blank-line paragraph counts are usually one. Nonempty line counts are the better description of how these posts are broken up. Heading marks are rare. Bullet or numbered lines are common in only some blog subsets. Question marks occur inside posts more often than they open or close them. X character p95 sits on the 280-character platform limit, and a few percent of posts are longer; that character limit is not the token ceiling.

| Medium | n | words p50 / p90 | tokens p50 / p95 | lines p50 | ceiling | headings | bullets | opens ? | closes ? | over char limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cleaned_conventional | 2589 | 605.0 / 1654.8 | 841.0 / 2925.6 | 35.0 | 3072 | 0.0066 | 0.1908 | 0.0842 | 0.0236 | None |
| cleaned_dear_saastr | 798 | 397.5 / 698.3 | 526.5 / 1087.5 | 22.0 | 1536 | 0.0063 | 0.1429 | 0.8622 | 0.0652 | None |
| cleaned_qa_article | 79 | 338.0 / 636.8 | 445.0 / 1145.4 | 23.0 | 1536 | 0.0 | 0.0127 | 0.9241 | 0.038 | None |
| cleaned_x_original | 24277 | 20.0 / 45.0 | 36.0 / 85.0 | 3.0 | 96 | 0.0002 | 0.0325 | 0.1414 | 0.0366 | 0.0497 |
| cleaned_x_reply | 0 | None / None | None / None | None | None | 0.0 | 0.0 | 0.0 | 0.0 | None |
| cleaned_x_repost_or_quote | 0 | None / None | None / None | None | None | 0.0 | 0.0 | 0.0 | 0.0 | None |
| cleaned_linkedin_jason_post | 1542 | 46.0 / 259.8 | 60.0 / 543.85 | 1.0 | 768 | 0.0 | 0.0 | 0.0992 | 0.035 | 0.0 |
| cleaned_linkedin_jason_other_format | 396 | 24.0 / 55.5 | 31.0 / 105.75 | 1.0 | 128 | 0.0 | 0.0 | 0.0909 | 0.0253 | 0.0 |
| cleaned_linkedin_other_author | 68 | 91.0 / 301.7 | 142.5 / 619.7 | 1.0 | 768 | 0.0 | 0.0 | 0.1618 | 0.0147 | 0.0 |
| train_blog_conventional | 1419 | 781.0 / 1871.0 | 1092.0 / 3140.0 | 43.0 | 4096 | 0.0063 | 0.2502 | 0.0733 | 0.0268 | None |
| train_blog_dear_saastr | 159 | 468.0 / 799.0 | 629.0 / 1350.9 | 25.0 | 1536 | 0.0126 | 0.2327 | 0.8868 | 0.044 | None |
| train_blog_qa | 22 | 385.5 / 1135.0 | 496.0 / 1743.4 | 23.5 | 2008 | 0.0 | 0.0 | 0.8636 | 0.0455 | None |
| train_blog_opening | 800 | 208.0 / 239.1 | 290.0 / 355.05 | 12.0 | 384 | 0.0013 | 0.095 | 0.1562 | 0.0437 | None |
| train_blog_continuation | 600 | 509.0 / 1666.2 | 706.0 / 2837.15 | 25.0 | 3072 | 0.0017 | 0.2667 | 0.0433 | 0.0517 | None |
| train_x | 700 | 21.0 / 48.0 | 34.5 / 83.0 | 3.0 | 96 | 0.0 | 0.0314 | 0.1343 | 0.0214 | 0.0471 |
| train_linkedin | 300 | 133.0 / 439.4 | 175.0 / 680.1 | 1.0 | 768 | 0.0 | 0.0 | 0.1133 | 0.0233 | 0.0 |

## Gaps between trained tasks and the application

The active adapter's social supervision is one generic X prompt and one generic LinkedIn prompt. Neither prompt names the post that was used as the target. Topic-conditioned social generation therefore changes the instruction and is recorded as a deviation. Blog articles, openings, and continuations already name the article. Dear SaaStr and other question-answer articles share the blog instruction; they differ in length and shape, so they get separate profiles rather than a new instruction. The desired application asks for a finished post in a requested medium. Openings and continuations are trained tasks, not the default application request. The YAML format specs impose headings, a single LinkedIn list, and a numbered X thread. Those shapes are not the empirical defaults in the training posts, so they stay an optional tested component rather than the medium contract.

## Evaluation reserves

The execution file holds 7 validation X rows and 9 validation blog rows, and no validation LinkedIn rows. Those X rows use the same generic prompt as training. They stay unread as references and are not generation targets. The October assignment file was counted and its text was not loaded. It contains 1400 validation X rows, 121 validation LinkedIn rows, 1403 test X rows, and 123 test LinkedIn rows. Those splits stay preserved. There is no separate consumed social panel in this phase. The 376 reserved families are blogs and are not a social reference distribution.

Platform character limits are not token ceilings. X's public 280-character limit and LinkedIn's roughly 3,000-character limit are recorded beside the token distributions in `MEDIUM_PROFILES.json`.

YouTube transcripts are present in the cleaned directory and absent from the executed multitask mixture. They are not a generation contract for this adapter.

