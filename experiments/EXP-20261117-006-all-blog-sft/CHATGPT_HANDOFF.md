# Handoff

1. Of the 3,466 cleaned blogs, 2,721 were eligible and each was trained once as a complete article. The visit file also has 1,361 openings and 1,020 continuations from that same set.

2. 745 blogs were excluded. Every id and reason is in `raw/excluded_blogs.jsonl`. The largest reasons are prompt-target overlap (448), a near-duplicate sibling already kept (88), prior family quarantine (48), and uncertain authorship (48). Also excluded: gold-family records, collaborative or third-party bylines, unresolved ownership, cross-split duplicates, incomplete or ellipsis reviews, and session roundups. Session roundups were not added back to reach 3,466.

3. 1,085 eligible blogs never appeared in any checkpoint-250 blog visit. 1,124 were not in its complete-article visits. The unseen set is mostly the 545 validation and 539 test blogs that this run deliberately trained on.

4. The frozen run used 3,843,024 supervised tokens and 319 optimizer steps. Warmup was 10 steps. Peak learning rate was 1e-4. Host RAM stopped the process at steps 67, 126, 160, and 261. Each resume kept the optimizer, scheduler, and RNG. The mean logged step loss across all 319 steps is 2.199.

5. On eight development blogs, full-draft style distance moved from 0.693 at checkpoint 250 to 0.628, and the first 200 words moved from 0.747 to 0.698. Both are closer to a corpus profile that this training can overlap. The drafts sound like the same stock openings checkpoint 250 already uses. One draft pastes a tweet. This is not evidence that blog coverage alone caused the change, because the social tasks, token count, step count, and schedule all changed too.

6. Yes, on this sample. All eight all-blog drafts stopped by end of sequence, at a mean of 715 tokens and 559 words, under the 2,008-token ceiling. Six of eight ended on a sentence. Checkpoint 250 also stopped by end of sequence, at 564 tokens, with three of eight sentence-final.

7. There is no independent external author set. The development prompts were checked against training titles and still overlap them by topic words. October 2026 was not used.

8. Keep this adapter experimental. Do not replace checkpoint 250. The final adapter is `experiments/EXP-20261117-006-all-blog-sft/adapter/final`, SHA-256 `eff78847eb2caa91bce42ce5fdb10681323ce17f3545410c5a945d521d34ef8c`. Checkpoint 250 is unchanged at `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
