# RAGs to Style pilot

Experiment: `experiments/EXP-20261122-001-rags-style-pilot/`. This is a checkpoint-250 adaptation of the paper’s ranking step. It is not a reproduction of the Flan-T5 training procedure. The paper fine-tunes Flan-T5 for 20 epochs at learning rate 5e-5, with maximum length 512 and beam size 4, on LaMP tweet and news-title profiles. That training was not run. The public Flan-T5 personalization setup is a different model, a different dataset, and a different decoder from the one-line Llama blog contract, so a full reproduction is a separate experiment rather than a missing line in this pilot.

## What was frozen before generation

Twelve validation titles and seed 260, copied from `EXP-20261121-007`. The no-retrieval arm is that experiment’s checkpoint-250 drafts, not a new sample. Decoding stays temperature 0.7, top_p 0.9, repetition penalty 1.15, maximum 2008 new tokens. The 32-topic test was not read.

Corpus: 1,642 admitted train blogs. Validation-panel families and frozen-test families were removed first. Each document is the first 400 words, embedded at 512 tokens.

The paper ranks a user’s documents by cosine similarity to the mean of that user’s style embeddings and keeps the top k. For one author that ranking does not depend on the title. k=1 is therefore the same document for every query. The nearest document is `blog:2724`, “5 Interesting Learnings from Palantir at $2B in ARR,” cosine 0.9958. That constancy is the formula, not a retrieval crash.

BM25 uses k1=1.5 and b=0.75 on the same 400-word openings, with the blog title as the query. It returned 11 distinct documents across the 12 titles. None of them is `blog:2724`.

Both retrieval prompts use the same wrapper. The only change is which opening is inserted:

`Example of this author's writing:` plus the 400-word opening, then the original one-line instruction. The opening is capped at 400 words so the prompt plus 2008 new tokens stays inside the 4096-token window.

Promotion rule, fixed before scoring: an arm is not promoted unless its paired October style mean is at most −0.05 and the interval lies entirely below zero, without a topic-coverage interval entirely below zero. Confirmation topics are not used unless that gate is met.

## Results

Difference is the retrieval arm minus the no-retrieval control. Twelve pairs, bootstrap seed 298, clusters are group ids. Lower style and perspective distances are closer to the October profile. Reference profiles are the existing validation profiles: 162 Dear SaaStr and 483 conventional blogs.

| Arm | Style | Perspective | Topic | Words |
|---|---|---|---|---|
| None | 0.662 | 0.511 | 0.913 | 699 |
| BM25 | 0.710 | 0.608 | 0.757 | 768 |
| Style centroid, k=1 | 0.658 | 0.557 | 0.836 | 632 |

| Contrast | Style | First 200 words | Perspective | Topic |
|---|---|---|---|---|
| BM25 minus none | +0.049 [−0.129, +0.238] | +0.113 [+0.000, +0.252], n=10 | +0.096 [−0.021, +0.231] | −0.156 [−0.258, −0.068] |
| Centroid minus none | −0.003 [−0.160, +0.154] | +0.082 [+0.031, +0.135], n=9 | +0.046 [−0.069, +0.162] | −0.077 [−0.180, +0.024] |

Word and token intervals include zero for both arms. BM25 finished 9 of 12 on EOS. The centroid arm and the control each finished 11 of 12 on EOS.

The style-embedding exemplar and BM25 do not retrieve the same article. Neither arm moved full-draft style closer by the predeclared margin. Both moved the first 200 words farther from the style profile, and those intervals exclude zero. BM25 also lowered topic coverage, and that interval excludes zero. No arm was promoted. No confirmation set was generated.

## Fidelity

| Field | Value |
|---|---|
| Core mechanism implemented | The ranking step, yes. One author makes k=1 a constant document. |
| Exact original-paper reproduction | No. Flan-T5 training, LaMP, and beam search were not run. |
| Adapted experiment | Yes, on checkpoint 250. |
| Experimental result | Yes. No retrieval arm beat the no-retrieval control on the frozen rule. |
| Confirmation | Not run. |
