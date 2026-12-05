# October 2026 comparison

Retrieval was off. The new adapter was generated once. The instruct baseline is the saved `kevin_base_llama31_rows.jsonl` file. Checkpoint 250 is the saved arm B from EXP-20261114-004. Neither historical arm was regenerated. A positive style or perspective difference means the new adapter is farther from the author.

Against checkpoint 250, pooled style is +0.245, interval [+0.188, +0.305]. Blog is +0.072 [+0.016, +0.139], LinkedIn +0.442 [+0.276, +0.619], and X +0.221 [+0.143, +0.294]. Perspective is +0.246 [+0.117, +0.389]. The blog perspective interval includes zero. LinkedIn and X perspective intervals do not. The fixed-length style difference on 51 blog and LinkedIn drafts is +0.063 [+0.014, +0.115].

Task adherence is −0.014 [−0.027, −0.002]. Writing quality is −0.274 [−0.407, −0.147], and the X drop is −0.667 [−0.944, −0.378]. Completion is +0.267 [+0.175, +0.358], carried by LinkedIn +0.433. Blog completion includes zero. Format and copy differences are zero. Copy failures are zero on all three arms.

Against the instruct baseline, pooled style is −0.230 [−0.299, −0.159]. That gain is the blog arm, −1.172. LinkedIn and X are farther than the baseline, +0.233 and +0.249. Pooled perspective includes zero.

Checkpoint 250 stays the selected adapter. The new file is `6d74366c3f694fe0612277bb32f9af74e7aa46892043ee763684be030c9e461f`. It is not a replacement.
