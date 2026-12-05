# Handoff

1. Yes. The 448 `prompt_target_overlap` flags are title phrases repeated in the article. They are not instruction boilerplate, broken chat boundaries, or evaluation leakage. A title repeated in its own article is ordinary for this corpus.

2. 434 blogs can be recovered with the authentic body kept. 14 stay out: 4 gold-family, 3 third-party, 3 trailing-ellipsis, 2 uncertain authorship, and 2 near-duplicates (`blog:797`, `blog:1432`). No heading was stripped.

3. The addition would be 434 complete articles, 430 openings, and 430 continuations, and 285,100 more complete-article supervised tokens. That is a real increase in count. 384 of the 434 are Dear SaaStr posts, against 229 already trained, so the new text is more of one format rather than a new kind of long-form essay. Forty of the recovered blogs embed a tweet.

4. No substantial over-copying showed up in the eight development drafts. The seven and two match counts collapse to three short phrases: a recurring "classic SaaStr" footer, one clause from `blog:2371`, and one clause from `blog:591` in a checkpoint-250 draft. The dated tweets and `t.co` links in three all-blog drafts are not those URLs from training. They are the learned `pic.twitter.com` / `@jasonlk` format, which already appears in hundreds of trained blogs, with fabricated links and dates.

5. Do not launch another fine-tune from this audit. Keep the experimental all-blog adapter and checkpoint 250 as they are. The omission should be recorded, and the next step is an independent evaluation that does not use these blogs or the October panel as a holdout. A corrected training run becomes reasonable only if that evaluation says the missing Dear SaaStr coverage is the actual gap.
