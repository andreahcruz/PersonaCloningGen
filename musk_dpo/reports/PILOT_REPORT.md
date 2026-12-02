# Musk DPO pilot: quality-control report

300 tweets from the train split, two runs on a Colab L4. Run 1 (prompts v3) found a length problem, so it was fixed
and run 2 (prompts v4) regenerated only the neutral rewrites. All numbers below are from run 2 unless marked.
Nothing was trained.

## What each pair is

- **prompt:** a neutral content brief written by the base model (or, for comparison, a synthetic title)
- **chosen:** Elon's real tweet
- **rejected:** a neutral rewrite of the same tweet by the base model (or, for comparison, the base model's own post
  written from the prompt only)

Generator: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (the unadapted base model). Judge:
`unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (a different family, so it doesn't grade its own writing). Checks on the
laptop: NLI (`cross-encoder/nli-deberta-v3-base`), sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`),
embeddings (`all-MiniLM-L6-v2`) and deterministic rules.

## Which combination gives the best pairs (Task 6)

| Prompt | Rejected | Accepted (of 300) | Meaning kept (NLI, min of both directions) | Rejected/chosen length |
|---|---|---|---|---|
| **brief** | **neutral rewrite** | **144 (48%)** | 0.88 | 1.15 |
| title | neutral rewrite | 185 (62%) | 0.89 | 1.17 |
| brief | base model's own post | 133 (44%) | 0.18 | 1.02 |
| title | base model's own post | 135 (45%) | 0.01 | 1.00 |

- **The neutral rewrite is the right rejected answer.** It keeps the meaning (NLI 0.88), so the only real difference
  is style. The base model's own posts are about the same topic but say different things (NLI 0.01 to 0.18), so DPO
  would also learn content preferences from them. Keep them only as a "generated negatives" comparison arm.
- **Brief vs title as the prompt:** titles pass more often (62% vs 48%) because they are easy to make. But a title
  says very little ("Tesla Summon update"), so at test time the model would have to invent the content. The brief
  carries the content and the stance, which is what Kevin's doc asks for. Recommended: **brief + neutral rewrite**.
- **Length:** run 1 rewrites were 1.32x longer than the tweet in 85% of pairs, so DPO could have learned "shorter
  wins". Prompt v4 gives the word count: 1.15x, 64%. The **length-balanced file** (rejected at most 1.25x the tweet)
  keeps 102 brief pairs with a mean ratio of **1.04** (longer in 50%, shorter in 20%). One more pair was removed after reading it by hand (`manual_exclusions.json`), so the file has **101 pairs. This is the file to train on.**
- Short tweets (6 to 11 words) pass least: 36 of 91, against 57 of 106 long ones.

## Why pairs were set aside

Nothing is forced into a pair. 155 tweets were quarantined for brief + rewrite (`quarantine.jsonl`, with reasons).
The main reasons:

- **Brief:** 44 tweets got "UNCLEAR" on both briefs (the model saw they need missing context), and 66 brief
  candidates copied 5+ words of his wording.
- **Rewrite:** meaning or stance changed (checked by NLI plus Qwen, see below), names missing (49), numbers missing
  (26), sentiment shift, or still too long.
- **Briefs overall:** 390 of 600 brief candidates passed, and 219 of 300 tweets have at least one passing brief.
  Titles: 291 of 300 passed.

**Judge reliability:** on rewrites, NLI and Qwen agree on 678 of 900. Qwen says "meaning changed" on 136 where NLI
says the meaning is kept, and that is often about tone, not facts. So a Qwen flag only rejects a pair when NLI or the
number and name checks back it up. Unbacked flags are logged (180) and could be reviewed by hand.

## Manual inspection (Task 6)

25 pairs to judge by hand are in `inspection_sample.md`. What I saw in the sample:

- **Most pairs are what DPO needs.** "Btw, I'd like to apologize for Twitter being super slow ... >1000 poorly
  batched RPCs!" vs "I would like to apologize for the poor performance of Twitter ... over 1,000 poorly batched
  RPCs". Same content, different voice.
- **Incomplete brief that the checks missed:** the solar-roof brief leaves out "deployment this year in the US,
  overseas next year". The chosen tweet then contains facts the prompt never asked for.
- **Softened phrase:** "Pantheon level" became "on a par with prominent authors".
- **Weak contrast:** "Tesla product announcement at noon California time today" vs the same sentence with "will take
  place" and a period. It is valid, but it carries little style signal.
- **Jokes lose their joke:** "If I dig my grave deep enough, maybe it comes out other side of Earth 🤔" became a
  literal statement. Arguably that is right for a neutral version, but NLI is borderline (0.50).

## Cost and speed (Colab L4, 4-bit, batch 16)

| Stage | Calls | New tokens | GPU seconds |
|---|---|---|---|
| Briefs (2 per tweet) | 600 | 27,070 | 627 |
| Titles | 300 | 2,599 | 34 |
| Neutral rewrites (3 per tweet, one run) | 900 | about 32,000 | about 470 |
| Base-model posts | 775 | 22,353 | 275 |
| Qwen checks (one run) | about 2,140 | about 145,000 | about 950 |
| **Total for 300 tweets** | | | **about 40 min (about 8 s per tweet)** |

The laptop checks took about 9 minutes on CPU for 300 tweets.

## Next: the rest of the corpus

1. **Tier A, train split (1,526 tweets):** about 3.5 h on an L4 (roughly double on a T4). At the pilot rates that
   gives about 730 brief + rewrite pairs, or about 520 length-balanced.
2. **Validation split (188):** the same pipeline, for DPO validation loss. **test and chrono_test are never
   generated or used** until the final evaluation, and then only as held-out prompts.
3. **More data:** tier B (12,470 posts with links, quote tweets, threads) and about 9,600 longer replies could be added
   after an LLM "is this self-contained?" check. Each one needs its own QC rate before it is trusted.
4. **To run it:** `select_pilot.py --n 2000` (or a new input built from the split manifest) gives a new input file;
   set `INPUT_SHA256 = None` in the notebook and run; then run `qa_and_build.py` and `make_length_balanced.py`.

## Limits

- The checks are automatic. 25 pairs have been looked at by hand, not 300.
- Briefs come from the tweet, so they describe it closely. Kevin's doc notes the model should later be tested on
  independently written prompts.
- The tweet corpus license is unclear and X restricts AI training on its content. Keep the data private and label
  any generated output as synthetic.

## Correction (same day)

Three checks in the first version of `qa_and_build.py` never fired because of a text-encoding slip: slang
("lmk", "gonna", "lol") and contractions were not counted as his style markers, and the "using the phrase ..."
brief rule never matched. After the fix, 100 of the 103 length-balanced pairs are identical. One pair dropped (its
brief copied his wording), and two picked a different rewrite. One of those new picks changed his stance ("Epic is
right" became "according to Epic"), so it was removed by hand. Final file: 101 pairs. The numbers above are after
the fix.
