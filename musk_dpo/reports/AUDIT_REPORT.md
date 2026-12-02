# Elon Musk tweet corpus: audit (Task 1)

## Source

- **Dataset:** "Elon Musk Tweets 2010 to 2025 (April)" by Dada Lyndell on Kaggle
  (`dadalyndell/elon-musk-tweets-2010-to-2025-march`, last updated 2025-04-13).
- **Collection:** the author scraped @elonmusk and merged four older Kaggle datasets (andradaolteanu "All Elon Musk's
  Tweets", micheldc55 "tweets from Bill Gates, Elon Musk and Ed Lee", kingburrito666 "Elon Musk Tweets 2010 to 2017",
  zjjc123 "Elon Musk Tweets" 2021 to 2023). It was compiled for an article in The Insider (2025-03-12).
- **License:** listed as "Other (specified in description)", but the description does not name one. Treat it as
  unclear. X's terms also restrict scraping and AI training on its content. Fine for a class research pilot, but
  the raw data should not be redistributed or committed to the public repo.
- **Files:** `all_musk_posts.csv` (55,099 rows, 24 columns) and `musk_quote_tweets.csv` (7,273 rows: the post he
  quoted plus his quote text).
- **Checksums (SHA-256):** zip `0ebe832a…6292`, `all_musk_posts.csv` `e3a2d1ce…2f54`,
  `musk_quote_tweets.csv` `fab5dcf2…eb27ef`. The raw files are kept unchanged in `raw/kaggle_dadalyndell/`.

## Columns

`id, url, twitterUrl, fullText, retweetCount, replyCount, likeCount, quoteCount, viewCount, createdAt,
bookmarkCount, isReply, inReplyToId, conversationId, inReplyToUserId, inReplyToUsername, isPinned, isRetweet,
isQuote, isConversationControlled, possiblySensitive, quoteId, quote, retweet`

Type flags are filled for 55,009 of 55,099 rows. For the rest we use the text (`RT @` = retweet, leading `@` = reply).

## Coverage

2010-06-04 to 2025-04-13. The corpus is heavily weighted to recent years:

| Year | Posts | | Year | Posts |
|---|---|---|---|---|
| 2010-2014 | 1,075 | | 2021 | 3,139 |
| 2015-2017 | 2,934 | | 2022 | 5,390 |
| 2018 | 2,293 | | 2023 | 10,691 |
| 2019 | 2,939 | | 2024 | 16,938 |
| 2020 | 3,372 | | 2025 (to Apr 13) | 6,328 |

## What the posts are

| Kind | Posts | Note |
|---|---|---|
| Reply to someone else | 37,999 | 69%, usually needs the other person's post |
| Quote tweet | 7,356 | the quoted post is available for all of them |
| Original | 5,933 | the main source for the pilot |
| Part of his own thread | 2,705 | 2,020 threads |
| Retweet | 1,106 | not his writing |

Length (words, without links and @mentions): median 6 for all posts, 9 for originals. 25% of all posts have 2
words or fewer.

| Label | Posts |
|---|---|
| Under 6 words | 26,945 |
| Has a link | 5,173 (734 are only a link) |
| Only emoji | 2,066 |
| Context-dependent (reply, quote, "This"/"Exactly"-style opener, or a short post with a link) | 48,459 |
| Joke or meme cue (🤣, lol, haha, 💯, 🔥) | 3,828 |
| Promotional (order now, livestream, giveaway, ...) | 275 |
| Exact duplicate (same text without links and mentions) | 1,233 |
| Near duplicate (same letters, ignoring punctuation, numbers, emoji) | 1,514 |
| Whole post is a quotation of someone else | 22 |
| Not English-like | 123 |

## Labeled, cleaned dataset

Nothing is deleted. `data/labeled_posts.jsonl` has every post with its original text and all labels above, plus a
tier and the reasons:

| Tier | Posts | Rule |
|---|---|---|
| **A_eligible** | 2,077 | his own original post, self-contained, no link, 6+ words, not a duplicate, not promo, not a quotation |
| B_ambiguous | 12,470 | usable later with more care: has a link, quote tweet, thread part, promo, short, or context-dependent |
| C_excluded | 40,552 | retweets, replies to others, no text, duplicates, not English |

Tier A median is 17 words (10th to 90th percentile: 8 to 30). It covers every year from 2011 to 2025 (19 to 308 per
year). 545 of them contain a number and 49 have a joke cue.

**Room to grow later:** about 9,600 replies are 12+ words with no link and no "This"/"Exactly"-style opener. Some
of them are self-contained opinions, and an LLM self-containment check could move them into tier B or A.

## Splits (Task 5, made before any generation)

- **Chronological holdout:** every post from 2024-10-01 on goes to `chrono_test`.
- **Everything earlier** is split 80/10/10 by group, not by post. Near-duplicates and parts of one thread share a
  group, so they never land in two splits. A group that crosses the cutoff goes entirely to `chrono_test`.

| Split | Tier A | Tier B | Tier C |
|---|---|---|---|
| train | 1,526 | 5,997 | 26,044 |
| val | 188 | 766 | 3,285 |
| test | 185 | 772 | 3,234 |
| chrono_test | 178 | 4,935 | 7,989 |

Leakage check: 14 tier A posts outside train share an 8-word run with some train post (val 8, test 4, chrono 2).
They are listed by the check and can be left out of evaluation.

Files: `data/split_manifest.jsonl` (id, split, group, tier, kind, text SHA-256 for every post) and
`data/splits_manifest.json` (checksums, cutoff, salt, counts). **test and chrono_test are never used for prompts,
retrieval, selection or tuning.**

## Pilot input (Task 6)

300 tier A tweets from **train only**, spread over length (91 short, 103 medium, 106 long), topic (space, Tesla and
cars, AI and tech, X and media, politics and government, money and crypto, other) and era (99 from 2010-2017, 66
from 2018-2021, 135 from 2022-2024). File: `data/pilot_input.jsonl`.
