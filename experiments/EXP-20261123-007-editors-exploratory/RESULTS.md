# Exploratory EDITORS result

This is not the paper schedule. Diagnostic and both style adapters trained for 30 steps, rank 8, alpha 16, dropout 0. The paper uses dropout 0.1, two diagnostic epochs, and eight style epochs. The corpus is 126 automatic rewrites from 32 train documents. Six statements still contain first person or an exclamation mark. Evaluation articles were excluded. Factual drift was kept.

Peak allocated memory was 9,365 MiB. All 96 QKV modules produced a learned basis. Zero modules kept a zero B factor.

| Adapter | SHA-256 |
|---|---|
| Diagnostic | `090f850a27b892e8db57f704a99f30a16515f71db6b0b721be29ff550c2fbb45` |
| Style, no deflation | `385cace525960225a59e1befa4ff641fa422448f1ea172a1e6e55e654836108c` |
| Style, trained with deflation | `af56adcb1178ac908e96054a62ad84bc5a5e2276faf969487fc8ff81ee017907` |

Last training losses were 3.525 diagnostic, 3.087 plain style, and 3.101 deflated style.

## Four-title screen

The selection rule in `SELECTION_RULE.md` was written before generation. Four development titles, 96 new tokens, temperature 0.7, top_p 0.9, repetition penalty 1.15. October style and perspective, lower is closer. New digits are numbers in the output that are not in the title. This is not a full-article score and it is not compared with checkpoint 250.

| Arm | Style | Perspective | Words | New digits |
|---|---:|---:|---:|---:|
| A base | 2.773 | 0.828 | 76.5 | 0.5 |
| B deflation only | 2.708 | 1.035 | 78.2 | 0.5 |
| C style LoRA | 1.131 | 0.925 | 78.5 | 2.0 |
| D style LoRA with deflation | 1.085 | 0.763 | 74.0 | 1.5 |

Style moved closer for both trained adapters. Deflation alone did not. D is slightly closer in style than C and closer in perspective, with fewer new digits than C. The prompt was a raw string, and several outputs announce themselves as drafts, so the style drop is a short-screen observation rather than a blog-generation result. No adapter is promoted.
