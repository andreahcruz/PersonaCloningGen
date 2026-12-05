# Social label pilot quality audit

The pilot labeled 100 admitted training X posts and 100 admitted training LinkedIn posts. Author text was not rewritten. Labels are in `SOCIAL_LABEL_PILOT.jsonl` and do not contain the post body. Review packets with the body are in `raw/pilot_review_packets.jsonl` so the label can be checked against the source.

Model: local Ollama `qwen2.5:32b`, temperature 0, JSON output, the prompt in `config/label_social_pilot.py`. The 32B model answered all 200 calls. The 14B fallback was not used. `qwen2.5:32b` is the stronger local instruction model that fits this machine; it is not the October judge (`qwen2.5:14b`). File SHA-256: `99d79a233455e9ac126e8e4ec5e57dbd1f743f5a94aa460170057c786d025b4b`.

Command:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/label_social_pilot.py
```

Seed 298. Pool: admitted train only, from `experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl` (8,741 X posts, 458 LinkedIn posts). Validation, test, and gold-family rows were not labeled. No bulk run was started.

## What the sample actually covers

X strata are word quartile crossed with authorship (`confirmed_target_author` or `target_author_mentions_other`). Counts landed at 16–19 and 6–9 per cell, in proportion to those two authorship classes. Quartiles are all represented.

Three planned splits did not occur, and each has a source reason:

- `is_reply` and `is_repost_or_quote` are false on every raw and cleaned X row. There is no reply or repost subset to sample.
- Ellipsis endings are also absent from admitted training X (0 of 8,741). The 3,296 eligible cleaned posts that end in an ellipsis were already held out by admission. The pilot does not describe them.
- The status URL is present on every X row, so a “has URL” flag built from that field does not split the sample. Body links were not the stratum. Promotional X posts are 159 of 8,741 (1.8 percent). The proportional draw gave that cell no seat. Promo behavior on X was audited only where a selected post happened to be promotional, not as its own stratum.
- LinkedIn did include 3 promotional posts inside the 100, and both LinkedIn abstentions are event listings.

Original titles: blogs have titles and were not sent to the labeler. LinkedIn and X have no title field. The pilot is inferring a subject the source metadata does not store.

## Audit method

Every X post was read in full against its label. Every LinkedIn label was read against the post. LinkedIn posts longer than about 500 characters were judged from the opening plus the label, not from every later paragraph. The model’s own `risks` list was not treated as the audit. It often names generic harms (“misinterpretation”) that are not properties of the label.

A label is topic-correct when a reader of the post would accept the topic as the subject. It is training-suitable when that topic, used as the user instruction, would not fight the author text: the post is a piece of writing rather than a link or a dated advertisement, and the topic is not so vague or so wrong that the pair teaches a different request.

## X results

| Outcome | Posts |
|---|---:|
| Labeled | 73 |
| Abstained | 27 |
| Angle present among labeled | 20 |

Abstentions: 22 of 27 are right. They are truncated Quora lines, event listings, ticket sales, or sentences with no recoverable subject (`x-001`, `x-020`, `x-092`). Five abstentions drop a post that has a clear subject: `x-010` (a toxic employee compounding), `x-050` (follow up after 72 hours), `x-075` (Mailchimp’s headcount and ARR), `x-080` (alternating overload and boredom), `x-091` (sticking to easy tools). Short posts are not handled consistently. Some 13-word posts were labeled and some equally clear short posts were dropped.

Topic-correct among the 73 labels: 64. The nine that should not be used:

| Id | Problem |
|---|---|
| `x-006` | “effectiveness of traditional sales and marketing strategies” is broader than a stale playbook |
| `x-017` | “customer satisfaction with a web hosting service” does not match a WP Engine loyalty post |
| `x-032` | “interviewing early-stage CEOs” misses the claim that 100 customers is enough to speak with data |
| `x-045` | a fragment (“invest in yourself first”) received a general founder topic |
| `x-046` | “challenges and strategies in SaaS business” is too broad for a post about failing slowly |
| `x-055` | “business trends and investment” does not capture the quoted line |
| `x-067` | an event slogan was labeled as professional development |
| `x-072` | a joke about speaker hair is not a request a user would make |
| `x-077` | a Game of Thrones premiere joke was labeled as celebrity events |

Ten further labels match a link title and are still poor training pairs, because the author text is a pointer rather than the post: `x-004`, `x-016`, `x-018`, `x-024`, `x-035`, `x-047`, `x-068`, `x-069`, `x-076`, `x-090`. Training on them would supervise a URL, or a sentence that points at Quora, as the “complete X post.”

Training-suitable X labels: 54 of 100. That is 64 topic-correct labels minus those 10 pointers.

Angles: 9 of the 20 angles restate the whole post (`x-008`, `x-014`, `x-015`, `x-022`, `x-026`, `x-027`, `x-028`, `x-029`, `x-038`). On a 15-word post the angle is the answer. Those angles must be dropped even when the topic is kept. The other angles are shorter claims and can stay optional.

Company names and figures in the X topics that I checked were present in the post. I did not see an invented company. `Covid-19` was flagged by a digit heuristic and is not a leaked statistic.

## LinkedIn results

| Outcome | Posts |
|---|---:|
| Labeled | 98 |
| Abstained | 2 |
| Angle present among labeled | 36 |

Both abstentions (`linkedin-087`, `linkedin-099`) are event listings. That call is right. The abstain rate is too low for the same kind of post elsewhere in the sample.

Topic match is better than on X. Earnings and company recaps (Atlassian, Snowflake, Cloudflare, Figma, Gong) are named without copying the metric block into the topic. That is the shape we want: “Cloudflare's success in the B2B SaaS market” rather than the ARR and the margin. Argument posts such as raising prices, toxic employees, and the wrong CTO hire are likewise subjects a user could type, and the labels do not walk through the post’s list.

Weak topics: `linkedin-003` (“demo of an AI product” misses a rep who does not know the product), `linkedin-012` (the topic “threat to B2B app” is empty without the angle), `linkedin-066` (a hashtag paragraph that does not read like the rest of the corpus), `linkedin-085` (“digital marketing strategies” is broader than conferences, webinars, and blog posts).

One stance miss: `linkedin-017`. The post says a founder after $2M must keep the commercial roles and leave finance, routine product, and routine sales. The angle says to delegate non-strategic roles. The topic can stay. The angle should not.

Promotional or announcement posts that were labeled anyway: `linkedin-004`, `linkedin-025`, `linkedin-028`, `linkedin-030`, `linkedin-032`, `linkedin-050`, `linkedin-051`, `linkedin-052`, `linkedin-061`, `linkedin-063`, `linkedin-076`, `linkedin-086`, `linkedin-090`. The topics match the ads. They are consistent pairs and bad style-training pairs. The target is a dated invitation, a job ad, or a funding note. Held out of a style run, they are useful later only if the product is supposed to write that kind of post on purpose.

Training-suitable LinkedIn labels, after dropping those 13 and the 4 weak topics: 81 of 100.

Angles on the long LinkedIn posts are usually one sentence of thesis, not a rewrite. Keep them optional. Drop `linkedin-017`’s angle and `linkedin-012`’s angle, which names Claude and thereby gives away the post.

## Instruction realism

The usable topics read like requests: “sending investor updates,” “raising prices as a growth strategy,” “signs a VP of Sales is struggling.” They do not read like summaries of the author’s examples. The failures are the vague ones, the joke, the misread WP Engine post, and the link titles.

Nothing in the audited labels invented a company or a statistic that was not in the post. The failure mode is copying a real detail into the instruction (a year, a round size, a company on an earnings post) or, on short X posts, putting the whole claim in the angle. Earnings-post company names are acceptable user topics. Angles on posts under 40 words are not.

## Decision

Do not bulk-label the 8,741 X posts or the remaining LinkedIn posts on this prompt. The X usable rate is 54 percent, and short posts plus link pointers are where it fails. LinkedIn is usable at 81 percent only after a promo holdout the model did not apply.

Before a full run, change the label prompt in three ways and rerun this same 200 as a regression check:

1. Abstain when the body is a link, a truncated question, a job ad, or an event listing, even if a title can be guessed.
2. Do not emit an angle when the post is under 40 words.
3. Keep the topic to the subject. Do not include the post’s numbers.

The 54 X labels and 81 LinkedIn labels marked training-suitable above can be reviewed by hand and then used in a later social-instruction experiment. They are not an input to the first full-document run, which should keep checkpoint 250’s current social instructions so the auxiliary-task comparison stays interpretable.

## Rerun of the same 200, prompt v2

Command, after the prompt and the mechanical gates were frozen:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/label_social_pilot.py rerun
```

Same 200 source ids, same order, same `qwen2.5:32b`, temperature 0. Author text was not rewritten. Output: `SOCIAL_LABEL_PILOT_RERUN.jsonl`, SHA-256 `904fc0aa271a7fc0e8eef2840cbfa4ca7ca72db089cc6aa7d446a058889dd17b`. The v1 file is unchanged, SHA-256 `99d79a233455e9ac126e8e4ec5e57dbd1f743f5a94aa460170057c786d025b4b`.

The new prompt tells the model to abstain on links, title-plus-link posts, pure promotions, event listings, ticket sales, and job ads, and to leave the angle empty under 40 words or when the argument is not stated. Code then forces three gates: drop any angle when the post has fewer than 40 words, abstain when a link remains and fewer than 12 words are left, and abstain when a promotion phrase matches and the post has fewer than 80 words. Those gates are recorded as `abstain_rule` and `angle_suppressed`.

| | v1 | v2 rerun |
|---|---:|---:|
| X abstain | 27 | 40 |
| X angle present | 20 | 9 |
| X angle on a post under 40 words | 9 of the restating angles | 0 |
| LinkedIn abstain | 2 | 7 |
| LinkedIn angle present | 36 | 76 |

What the identified errors did:

- Nine of the ten X link pointers now abstain (`x-004`, `x-016`, `x-024`, `x-035`, `x-047`, `x-068`, `x-069`, `x-076`, `x-090`). `x-018` is still labeled from a truncated Quora question. `x-070`, which the first audit had counted as suitable, is a title plus a link and now abstains. That call is right.
- `x-067` and `x-072` now abstain. `x-077`, the Game of Thrones joke, is still “celebrity events.”
- `x-006`, `x-045`, and `x-046` are still too broad or too fragmentary to use. `x-032` still misses the point in the topic, and the angle now includes “100 customers.”
- The five clear short posts that v1 dropped are still dropped: `x-010`, `x-050`, `x-075`, `x-080`, `x-091`. No v1 abstention was turned back into a label.
- Angles under 40 words are gone. Twenty-nine X angles were removed by the word gate. `x-014` is 44 words, so the gate left an angle that still restates the post.
- Five of the thirteen LinkedIn promotions now abstain (`linkedin-004`, `linkedin-028`, `linkedin-030`, `linkedin-032`, `linkedin-051`). Eight are still labeled, including the RevenueCat job ad, the funding note, the CFO summit invitation, and the SaaStr Annual listings (`linkedin-025`, `linkedin-050`, `linkedin-052`, `linkedin-061`, `linkedin-063`, `linkedin-076`, `linkedin-086`, `linkedin-090`). The 80-word gate does not catch a long event post, and the model often does not either.
- `linkedin-017` still says the founder should delegate non-core roles. The post says the opposite about the commercial roles. `linkedin-012` still puts Claude and the whole claim in the angle. `linkedin-003`, `linkedin-066`, and `linkedin-085` are still vague.

Of the 54 X topics the first audit called suitable, 53 are still labeled. The one that flipped, `x-070`, should have been out. `x-017`’s topic is now the WP Engine upgrade rather than “web hosting customer satisfaction,” so it can be kept if the angle is deleted. Net usable X topics stay about 54 only after that swap and after dropping every leaking angle. Usable LinkedIn topics stay 81. None of those 81 flipped to abstain. The raw `proposed_instruction` is not safe to train on when an angle is present.

## Fresh sample, same frozen rules

The rules were not changed after the rerun. A second draw, seed 299, took 100 X and 100 LinkedIn posts from admitted training documents that were not in the first 200.

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/label_social_pilot.py fresh
```

`SOCIAL_LABEL_VALIDATION.jsonl`, SHA-256 `7e9414a7be0a511f3cda0ed8a6883fd9ba56772d71f40ede164be740e07aee25`. All 200 are `split: train`. All 200 source ids are new. Bodies were read from the cleaned source files. One line in `raw/pilot_validation_packets.jsonl` was split by a raw line break inside a post, so the packet file is not a clean jsonl. The public label file is.

| | Fresh X | Fresh LinkedIn |
|---|---:|---:|
| Abstain | 42 | 3 |
| Angle present | 7 | 78 |
| Angle on a post under 40 words | 0 | 0 |
| Mechanical link-only abstain | 2 | 0 |
| Mechanical promo abstain | 0 | 0 |

I read each fresh label against the post. This read was not used to change the prompt.

X. Most abstentions are Quora links, ticket lines, event listings, or sentences with no recoverable subject. One clear post was dropped: `fresh-x-015`, a co-founder who is already worried about the problem. The rest of the abstentions I would keep.

About 38 of the 58 X labels are usable user topics: using your own product, behaving in a CEO meeting, redlines, a VP of Sales at the wrong stage, down rounds, board meetings, slow responses, late payments. The other 20 should not be trained on. They are title cards (`fresh-x-003`, `fresh-x-009`, `fresh-x-014`, `fresh-x-041`, `fresh-x-060`, `fresh-x-070`, `fresh-x-074`), a Quora pointer the word gate missed (`fresh-x-080`), an event schedule (`fresh-x-038`), a SaaStr AI 2026 invitation whose angle copies “85%” and “47%” (`fresh-x-088`), jokes (`fresh-x-017`, `fresh-x-047`), or topics too vague to constrain the post (`fresh-x-010` “traffic,” `fresh-x-016` “personal journey,” `fresh-x-085` “investing,” `fresh-x-096` “writing tips”). I did not see an invented company. I did not see a stance that reverses the post. The failure is still a pointer or a promo receiving a plausible title, and an angle that restates a short post (`fresh-x-035`, `fresh-x-094`, `fresh-x-099`).

LinkedIn. The three abstentions are job ads and an “AI Day” invitation. That part is right. Ten more promotional or title-card posts were labeled anyway: `fresh-linkedin-002`, `fresh-linkedin-003`, `fresh-linkedin-056`, `fresh-linkedin-059`, `fresh-linkedin-065`, `fresh-linkedin-068`, `fresh-linkedin-078`, `fresh-linkedin-080`, `fresh-linkedin-084`, `fresh-linkedin-094`. Argument posts are in good shape. Topics such as quitting into a thin hiring market, customer-success calls turning into upsells, a mis-hired CRO, and AI deflecting buyers match the posts and do not reverse them. Earnings recaps (Figma, Palantir, the 2x ARR club) name the company without pasting the metric block into the topic. Two labels are weak: `fresh-linkedin-023` is again “digital marketing strategies,” and `fresh-linkedin-096` puts an untranslated fragment into the angle. Drop that angle. The topic can stay.

About 86 of 100 fresh LinkedIn topics are usable after those holdouts. That is the same pattern as the rerun, not a better promo abstain rate. The model abstained on 3 of roughly 13 promo-shaped posts in this draw.

## What the two checks say together

The 40-word angle gate does what it was asked to do. Short X angles no longer restate the post. Link pointers improved on the rerun and are mostly abstained on the fresh draw, except when the link text itself is a full question (`x-018`, `fresh-x-080`). Pure promotions and event listings are not solved. A long invitation is still labeled with a topic that matches the invitation. That topic is realistic and still a bad style pair.

Do not bulk-label. Do not train on `proposed_instruction` while it still appends an angle. A later full label run needs another prompt change aimed only at job ads, event schedules, and “come to SaaStr” posts, then another frozen rerun of these same 200 before any new sample is drawn. Until that rerun, the usable counts are 53 remaining X topics from the first suitable set, plus `x-017` without its angle, and 81 LinkedIn topics from the first audit. The fresh 38 and 86 are a check on the frozen rules. They are not a training file.
