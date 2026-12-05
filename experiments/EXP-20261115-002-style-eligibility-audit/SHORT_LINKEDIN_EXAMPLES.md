# LinkedIn posts under 50 words

The length floor is a whitespace word count below 50. The same preparation function drops these rows before the other admission gates. `EXP-20261114-005` counted 1,197 such posts among 2,006 cleaned LinkedIn rows. This audit recounted `data/cleaned/jasonlemkinlinkedin.jsonl`, SHA-256 `da4361c56f93820291fb583d3386e7a211aadaf9e66d8d0a971873a9920ccbf2`, and got 1,197 again.

These posts were excluded before labeling. They never reached `SOCIAL_LABEL_PILOT_RERUN.jsonl` or `SOCIAL_LABEL_VALIDATION.jsonl`.

Tokens are Llama 3.1 body tokens, `add_special_tokens=False`. The repaired split assignment file has no row for any of these 1,197 cleaned lines, so none has a family id or a split. Ownership is the cleaned `author` field plus `attribution()`.

| Authorship | Posts |
|---|---:|
| `confirmed_target_author` (`author` Jason M. Lemkin, `author_source` html) | 838 |
| `target_author_mentions_other` | 339 |
| `confirmed_third_party` | 20 |

Word counts run from 5 to 49. Posts of 5–19 words: 351. Posts of 20–49 words: 846. A question mark appears in 165. A URL appears in 64. An ellipsis ending appears in 5. The existing promo regex matches 16. Body tokens run from 9 to 117.

The 50-word line sits inside the authentic range. Eligible LinkedIn posts, the 809 at or above 50 words, have a 25th percentile of 69 words. A 49-word post is a short post. It is often a finished one.

Judgments below are readings of the quoted posts only.

## Meaningful observations the floor removes

### `linkedin:1197`

21 words, 30 tokens. Author Jason M. Lemkin, source `html`. `confirmed_target_author`. No split row. Excluded by the 50-word floor.

> Trick to being a first-time VP: No later than Month 6, hire a Director who is better than you. Signficantly better.

Useful style and a recoverable topic. The misspelling is his. Exclusion is not justified for either use.

### `linkedin:810`

31 words, 38 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion. A keyword screen can misread “hiring” here as an announcement. The post is a confession about a hiring mistake.

> My biggest hiring mistake I've made past 5 years that I never made before: I hired folks who didn't really, really, really want the job So far, none have worked out

Useful for style and for a topic-conditioned pair.

### `linkedin:266`

35 words, 46 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> "This trait isn’t teachable. It’s not fixable with better training or stronger onboarding. A sales executive (and especially a leader) who doesn’t care enough to deeply understand your product before they join will never care."

A self-contained claim. Useful for both uses. The quotation marks do not make it someone else’s post.

### `linkedin:1586`

41 words, 53 tokens. Jason M. Lemkin, `html`, `target_author_mentions_other` because the attribution regex treats “Big Co” as a personal name. No split row. Floor exclusion.

> When you hire Big Co execs into a startup, They will spend a ton of time managing up. This is an important BigCo skill. But it can encourage a heavy level of baloney talk and unhelpful hand-waving in a small start-up.

Useful for both uses.

### `linkedin:988`

49 words, 56 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion. One more word and this post would have been eligible.

> I've talked to 3 different vendors in the past few weeks about switching to them. None were really willing to help with the migration. All said to just check in later when we could do it ourselves. So, stick with the outdated but already in production vendor we will.

A complete anecdote. Useful for both uses. This is the floor cutting a finished post.

### `linkedin:1533`

45 words, 60 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> Easiest way to find a 10x VP? 👉Take a risk and promote from within On paper, they may not know as much about the scaling side of the role. But they know your customers, product, team, market and you — cold. That’s worth a lot.

Useful for both uses.

### `linkedin:1244`

25 words, 34 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> "Don't think you need a VP of Eng, Product, Marketing, CS, or even ... Sales? That's because you've never worked with a truly great one."

Useful style. The topic is recoverable. It is a one-line opinion, and it is still a complete thought.

### `linkedin:1278`

31 words, 50 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> Early 2025 SaaStr Annual numbers: Revenue: 170% of 2024 Attendance: 194% of 2024 It's early so these numbers may not be that statistically significant But at least suggests "macro" isn't worse

His metric-aside voice. Useful for style. A topic can be named. It is also an event statistic, so a topic pair should not pretend it is a general essay.

## Questions

### `linkedin:100`

35 words, 54 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion. The source text ends without a closing quotation mark.

> "Atlassian is re-accelerating at $6B+ in ARR, to 23%+. AI is giving it a boost, albeit a modest one. And yet ... it's trading at just 4x forward revenues. Have the markets lost their minds?

Useful style, and the Atlassian valuation question is a recoverable topic.

## Link- or context-dependent lines

### `linkedin:1951`

17 words, 21 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> Here are the 10 things I needed to hear as CEO. So I'm telling them to you.

The ten things are not in the post. A teaser. Unsuitable as a complete target.

### `linkedin:1989`

14 words, 21 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> Hopefully 2020 is ending strong. But if it isn't, here's how to handle it.

The method is missing. Unsuitable as a complete target. A little of the voice is there, and not enough to supervise.

### `linkedin:1614`

15 words, 17 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> How do you pick from one seemingly successful startup over another? A quick guide here:

Pointer with no guide. Unsuitable.

### `linkedin:1880`

5 words, 9 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> sales, entrepreneurship, revenue, marketing, software

A keyword list. Unsuitable for both uses.

## Promotions, hiring, and event listings

### `linkedin:1551`

8 words, 13 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> I’m #hiring. Know anyone who might be interested?

A job ask with no role. Unsuitable for ordinary style or topic training.

### `linkedin:1955`

16 words, 20 tokens. Jason M. Lemkin, `html`, `confirmed_target_author`. No split row. Floor exclusion.

> Join US for 20% OFF this weekend -- before prices go way, way up on Tuesday!!

A discount line. Unsuitable.

### `linkedin:1048`

29 words, 53 tokens. Jason M. Lemkin, `html`, `target_author_mentions_other`. No split row. Floor exclusion.

> Join 300+ of the Top CMOs and VPs of Marketing in SaaS, Cloud and AI at the 3rd SaaStr Annual CMO Summit Thursday May 15th Apply here -> https://lnkd.in/guZRAGyV

An event listing. The topic of the event is readable. The post is still an invitation, so it is a poor ordinary style target.

## What the floor is doing

The 50-word rule removes 846 posts of 20–49 words, including finished arguments such as `linkedin:988`, `linkedin:1586`, and `linkedin:1533`. It also removes teasers, keyword lists, and ticket lines. Those latter posts are poor supervision because of what they say, not because they have fewer than 50 words.
