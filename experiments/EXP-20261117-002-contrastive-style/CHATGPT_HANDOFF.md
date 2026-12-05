# Handoff

Checkpoint 250 stays `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No discriminator was trained. The 150 rewrites were not regenerated.

The 10% suitable rate is mostly one check. The capitalized-token overlap rule is the only labeling failure on 43 pairs. Reading `blog-017` shows the names and the $32 billion figure still present. Shared-run failures are a different problem: 22 pairs share at least 18 words, and 37 more share 11–17. Those are copies, and they stay out. Real content changes also stay out, including the invented “$4 offering” in `blog-015` and the dropped $400 million and 20% growth in `blog-031`. The repair pass did not add a single suitable pair.

“However” appears in 56 rewrites and 2 authentic texts. A classifier could use that habit, the lost em dash, and the lost ellipsis without learning the author’s style.

Dropping only the entity rule would yield 58 pairs from text that already exists: 13 blog, 19 LinkedIn, 26 X, with 14 held-out families. That pool is still artifact-heavy. Do not train on it.

Next is a 20-passage rewrite pilot on these same sources. Reject a draft that adds “However,” “Additionally,” or “It is,” or that keeps a word run longer than 10. Keep the source’s number notation. Read the 20 before any larger batch.
