# Source coverage

Checkpoint 250 is unchanged: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

The admitted train pool is still 1,642 blogs, 458 LinkedIn posts, and 8,741 X posts. The executed checkpoint-250 file has 4,000 training visits plus 16 validation rows: 1,600 complete articles, 800 openings, 600 continuations, and 1,000 short posts (300 LinkedIn, 707 X visits, 1,007 distinct social sources). Six of those visits are session roundups and are left out of the new file: `blog:2409` complete and continuation, `blog:3055` complete, and `blog:3356` complete, opening, and continuation. The same title rule also drops any other "top 10 / most popular session" blog.

Social posts classified as link pointers, promotions, job ads, event schedules, reposts, or third-party quotations stay out. Short observations stay in. There are 7,806 topic-eligible train social posts. None of the still-unlabeled ones sit in a family that also appears in validation or test.

The new visit file keeps the checkpoint-250 order after the roundup removal. It does not add a second visit for a social post that is already in that order. Extra accepted posts are appended once.
