# X posts under 12 words

The length floor is a whitespace word count below 12. It is the gate in `experiments/EXP-20261111-007-multitask-preparation-repair/config/repair.py` that drops a row before authorship, gold-family, quarantine, and completeness gates. `EXP-20261114-005` counted 4,317 such posts among 24,277 cleaned X rows. This audit recounted the same file, `data/cleaned/jasonlk_originals.jsonl`, SHA-256 `e779f42fbb951d6ea4da9e8e35862563bd267d0fb635c2619aefb1ba593770c5`, and got 4,317 again.

These posts were excluded before labeling. They are not the labeler’s abstentions, and they are not the six short-but-eligible X rows Design A omitted so the visit count would divide by 16.

Tokens are Llama 3.1 body tokens with `add_special_tokens=False`. The repaired split file `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl` has no row for any of these 4,317 cleaned lines, so none has a source-family id or a train/validation/test assignment. Ownership below is the cleaned username plus the same `attribution()` function used for admission.

| Authorship | Posts |
|---|---:|
| `confirmed_target_author` | 3,158 |
| `target_author_mentions_other` | 1,158 |
| `confirmed_third_party` | 1 |

Word counts run from 2 to 11. There is no 0- or 1-word row. Posts of 8–11 words are 2,821 of the 4,317. Posts of 2–3 words are 189. A URL appears in 1,603. A question mark appears in 646. An ellipsis ending appears in 916. The existing promo regex (`saastra?i|join us|register|tickets`) matches 66. A separate mechanical screen that also treats “hiring,” “launch,” and “summit” as announcements is not a quality count: it catches real observations that merely use the word “hiring.”

The judgments in the sample are readings of these posts only.

## Meaningful short observations

### `x:1049` — useful voice, weak topic

8 words, 13 tokens. `username` `jasonlk`. `confirmed_target_author`, rule `explicit_target_attribution`. No split row. Excluded only by the 12-word floor.

> I love Replie.  
> But do you gotta ask.

The cadence is his. A topic is only the product name. Useful for style. A topic-conditioned pair would be thin. The floor is what removed it.

### `x:995` — one-line opinion

6 words, 11 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> Shopify crushes again
>
> What’s your excuse?

Useful style. A topic can be named, and the post is the reaction rather than an explanation. Reasonable to keep for style and to hold out of topic-conditioned generation.

### `x:11492` — short, and mostly a caption

4 words, 10 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> Simpler times.
>
> Dec 2019.

Authentic and slight. Little supervision either way. Exclusion is reasonable because the post does not stand alone, not because 4 is below 12.

### `x:15014` — a fragment

3 words, 3 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> subscriptions are everywhere

Too little prose for style or for a topic. Exclusion is justified on the text, and the floor happens to catch it.

### `x:14280` — context-dependent caption

7 words, 9 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> We found this on Mars in 2018

The sentence needs an image that is not in the text. Exclusion from both uses is justified.

## Questions and one-line opinions

### `x:8455` — a real question in his voice

9 words, 10 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> How did you find your first VP of Sales?

Useful style. A reader can name the topic. As a complete-post target it teaches a question rather than an answer, so it fits style supervision better than topic-conditioned article generation. The floor is not a reason to call it low quality.

### `x:9634` — a founder check-in

11 words, 18 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion. One more word and the ledger would have kept it.

> How was your February??
>
> Ahead of plan?  Tough?  Biggest customer ever?

Useful style. The topic, a monthly plan check, is recoverable. This is one of the clearest cases where the 12-word rule drops supervision we would want for voice.

## Link-only and context-dependent posts

### `x:11405`

2 words, 15 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> Oy
> https://t.co/NpWGaWAhxH

The post is a reaction to a missing target. Exclusion from both uses is justified.

### `x:5554`

2 words, 41 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion. The token count is the URL, not prose.

> https://saastr.com/join-daniel-dines-co-ceo-of-uipath-at-2023-saastr-europa-in-london-on-6-7-june/
> …

Link only. Exclusion is justified.

### `x:18093`

3 words, 23 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> EXACTLY
> https://x.com/Katie_Roof/status/846796537401290752
> …

A reply-shaped reaction to another post. The cleaned flag `is_reply` is false. Exclusion from standalone generation is justified.

### `x:22954`

11 words, 24 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> My answer to Has RelateIQ stopped moving the product forward?
> http://qr.ae/6gCJE

The question is readable, and the body is still a pointer to Quora. Unsuitable as the target of a complete X post.

### `x:15699`

8 words, 11 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> So many folks don't do this
>
> why not?

“This” is not in the post. Exclusion is justified.

## Promotions, announcements, and title cards

### `x:16022`

5 words, 20 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> We’re Hiring at SaaStr!
> https://buff.ly/2FfZzv2

A job announcement. Unsuitable for ordinary style or topic-conditioned essay training.

### `x:22899`

9 words, 21 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> Ok that's -3 tickets left.  Sign-up ASAP for
> http://SaaStrAnnual.com

Ticket sales. Unsuitable for either ordinary use.

### `x:318`

11 words, 32 tokens. `jasonlk`, `confirmed_target_author`. No split row. Floor exclusion.

> Grab 20% OFF using my VIP code here ->
> https://saastrannual2026.com/buy-tickets?promo=jason20
> …

A discount code. Unsuitable for either ordinary use.

### `x:3489`

10 words, 18 tokens. `jasonlk`, `target_author_mentions_other` because the attribution regex treats “Good Times” as a personal name. No split row. Floor exclusion.

> Good Times #saastreuropa
>
> See everyone for kickoff tomorrow at 9am!!

An event listing. The promo regex does not match it. Unsuitable for ordinary style or topic training.

### `x:2701`

8 words, 10 tokens. `jasonlk`, `target_author_mentions_other`. No split row. Floor exclusion.

> "5 Simple Tips to Quickly Improve Sales Performance"

A quoted title, not a post in his prose. Exclusion is justified.

## What the floor is doing

The 12-word rule mixes four populations: captions and link pointers, ticket and hiring lines, title cards, and short observations that are already a complete thought. The last group is real author text. `x:8455`, `x:9634`, `x:995`, and `x:1049` are the examples. Their exclusion is a length rule. It is not a finding that the writing is inauthentic or low quality.
