# Copying and format audit

The development-draft count of seven eight-word matches for the all-blog adapter, and two for checkpoint 250, counted training visits. Three distinct eight-word strings explain all nine visit hits. No weights or decoding settings were changed. The drafts are the existing files in EXP-20261117-006.

| Phrase | Draft | Training sources | What it is |
| --- | --- | --- | --- |
| "note an updated version of a classic saastr" | all-blog `dev_blog_02`, counted 5 times | `blog:2776`, `blog:2778`, `blog:2815`, `blog:284`, `blog:3454` | Recurring footer. Ordinary author boilerplate, not a distinctive passage. |
| "at least in the short term don t" | all-blog `dev_blog_03`, counted twice | `blog:2371` | One short clause from one article, seen again because that article has two task visits. |
| "make sure you re ready for a vp" | checkpoint 250 `dev_blog_05`, counted twice | `blog:591` | One clause of ordinary hiring advice from one article. |

None of these is a reproduced anecdote, a paragraph-length copy, or a social-media embed. The all-blog adapter is not showing substantial copying of training passages on these eight prompts. It does repeat a stock footer and one short clause.

The dated tweets are a different problem. Three all-blog drafts contain social formatting:

- `dev_blog_01` ends with `https://t.co/6z8LQ9WVpF` and "February 20, 2022".
- `dev_blog_03` contains two `@jasonlk` signatures, "December 12, 2020", "October 21, 2020", `https://t.co/BRwYFfZS7L`, and `pic.twitter.com/IaPcNqV9Qb`.
- `dev_blog_05` contains `pic.twitter.com/9uXw6c0QZp`.

Those exact URLs are not in the frozen training file. `@jasonlk` appears in 75 trained articles, and `pic.twitter.com` appears in 478. The format was learned from blogs that quote tweets. The specific links and dates in the drafts were not copied from a training article, so they are fabricated citations in a learned embed format. That is unwanted output-format contamination, not an authentic article quotation.

The 434 recoverable blogs contain 40 tweet embeds. The 2,721 already trained blogs contain 573. Adding the recovered set would not be the main source of this behavior.
