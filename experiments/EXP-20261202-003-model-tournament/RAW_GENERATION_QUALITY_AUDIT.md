# Raw generation quality audit

Ordinary generations are in `raw/generations.jsonl`. Scores are in `metrics/scored_generations.jsonl` and `CHECKPOINT_TOURNAMENT_RESULTS.csv`. Historical result files were not rewritten. The blind sheet is `metrics/blind_screen.md`, read before `metrics/blind_key.json` was used.

## What the automated checks separate

A draft can stop on a natural end-of-sequence token and still be unfinished. v2 requires a substance class of ok, a stop in {eos, corpus}, and no token-ceiling hit. Platform length is a separate field. On the confirmation panel the common unfinished reasons are:

- X, pass 2: 9 of 10 over 280 characters, with natural stops.
- X, epoch 2 step 1816: 10 of 10 over 280 characters.
- LinkedIn, pass 2 and interleaved step 3632: 4 of 10 over 3,000 characters each.
- Blogs: unpunctuated prose, a colon lead-in, or a signature or title line. Pass 2 had one blog token-ceiling hit. Joint step 120 had one on the screen.

v2's authentic false-negative rate is 0.0762, mostly short or unpunctuated blog lines and unpunctuated LinkedIn lines. That rate does not explain the X ranking. The X failures above are over the character limit, which v2 and v1 both reject.

Repetition, as a repeated 4-gram ratio, is low on the confirmation set. Means are about 0.000 to 0.012, with pass 2's extra-seed blogs at 0.021 and one interleaved extra-seed X cell at 0.049. Repetition is not the ranking failure.

## Source copying

`config/copy_check.py` hashed 1,133,532 eight-word windows from the coverage curriculum and compared them with the generations then on disk. Nine generations shared a window. The overlaps are stock phrases such as "hire a vp of sales until you have", "note an updated saastr classic", and "at the end of the day if you". None is a passage-length copy. The check was run on the screen generations. Later confirmation text was not folded into that file. Eight-word formula overlap is not treated as a failure.

Architecture retrieval overlap, measured the same way against the retrieved excerpts, was zero eight-word windows on all 72 screened arm drafts.

## Blind reading of 18 screen drafts

Labels were concealed. The reading was of screen drafts, not the confirmation panel.

- Interleaved step 3632, founder blog: long, staged by rep count, on the subject, and the strongest founder blog in the sample. This is the draft behind the screen style mean. The confirmation panel did not keep that advantage.
- Pass 2, founder blog: short, ends on a headline link, thin. Retention LinkedIn: on the subject, complete, and the best LinkedIn piece in the sample.
- Epoch 2 step 1816, founder blog: an ARR timeline in a recognizable voice, ending on a SaaStr link title. Its AI blog starts in that voice and then moves into generic framework headings.
- DPO step 735, founder blog: starts on the subject and dies at "More here" plus a link. Retention LinkedIn: drifts to SaaStr sponsors and Platinum Partners. AI X: a short on-topic post plus a YouTube URL.
- Coverage step 363, founder blog: very long and repetitive. That reading matches its far style distance.
- Joint step 120, AI X: a long essay, not an X post.

Ordinary drafts in this sample add unsupplied SaaStr anecdotes, dollar thresholds, and product names. That observation is from the blind read. It is not the grounded-writing result. The grounded probe is separate and rejects unsupported added amounts.

## What this audit does not claim

Confirmation prose was not reread blind. Family cells are one draft. A single sponsor-drift or link-ending draft illustrates a failure mode. The ranking uses the finished counts, platform counts, paired differences, and style means in `MEDIUM_SPECIFIC_MODEL_RANKINGS.md`.
