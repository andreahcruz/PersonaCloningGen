# Topic-free social instructions

The run finished. The decision is in `final_report.md`: retain token-mean checkpoint 250.

Question: does replacing the generic X and LinkedIn topic placeholders with format-only instructions improve social writing without weakening topic following or full-document blogs?

Control is the token-mean adapter at EXP-20261111-010 checkpoint 250. This run starts a fresh rank-16 adapter. Loss stays token-mean. The 4,000-visit order is unchanged. Only the 700 X instructions and 300 LinkedIn instructions change.

X becomes `Write an X post in the style of Jason Lemkin.` LinkedIn becomes `Write a LinkedIn post in the style of Jason Lemkin.` Assistant targets are unchanged. Blog articles, openings, and continuations are unchanged. Supervised-token counts on the social rows did not change. Prompt sequences shortened by 4,200 tokens on X and 1,800 tokens on LinkedIn.

The October comparison reuses EXP-20261112-001. A separate 12-prompt topic diagnostic is frozen in `config/topic_diagnostic.json` and is not part of the historical scores.
