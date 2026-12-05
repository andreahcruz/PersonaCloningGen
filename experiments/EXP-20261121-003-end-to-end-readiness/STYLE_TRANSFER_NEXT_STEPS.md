# Style-transfer next steps

The 12 windows in `experiments/EXP-20261121-002-pipeline-consolidation/raw/style_pairs.jsonl` stay as research artifacts. Their targets are verbatim train-owned sentences. None is `training_cleared` or `human_approved`. This note does not create a training file and does not train a model.

## What the failed rewrites lost

The extractive arm deleted only a leading “So,” “Look,” “Honestly,” “Folks,” “Listen,” “Well,” or “Now.” On all 12 windows the automated meaning checks stayed true and content dropout was 0.0. That arm did not lose an argument. It also did not create a style contrast.

`llama3.2:latest` at temperature 0 rewrote four windows. The same checker compared the rewrite with the verbatim target. Zero of the four stayed meaning-preserving. The recorded losses are:

| Window | Recorded loss | Content words absent from the rewrite |
|---|---|---|
| `blog:1012` | The name-pattern check failed. The missing capitalized span is “Master Your Product,” a heading rather than a person. Argument recall 0.944. Content dropout 0.182. | master, prospect |
| `blog:1303` | The qualification marker “not” is absent. Argument recall 0.136. Content dropout 0.812. | should, ensure, transparency, broken, possible, issues, nervous, genuine |
| `blog:1551` | The qualification marker “never” is absent. Argument recall 0.708. Content dropout 0.292. | answer, stepped, became, never |
| `blog:1823` | The number token “1” and the causal marker “if” are absent. Argument recall 0.250. Content dropout 0.857. | thoughts, haven, raised, before, remember, prove, yourself, still, really, probably |

The name check is a capitalized-span rule, so a dropped heading can fail it. The qualification and causal checks are marker rules. The content-word column is the rest of the loss: the rewrite no longer contains those target words. That is why these four rows cannot be training pairs.

## A human-reviewable construction procedure

Goal for the first batch: 20 to 30 pairs, including the 12 windows already chosen if a reviewer can write a faithful neutral side for them. Stop at 30 even if more windows are available.

1. Keep the target as the verbatim author window already stored, or take a new window from a train-owned article that the existing authorship filter already passed. Do not pull validation, test, gold, or the final blog test.
2. A person writes the neutral side in their own words. The neutral side states the same claim, the same numbers, the same named people and companies, the same exceptions, and the same because/if/until relation. It does not keep the author’s sentence rhythm on purpose, and it does not add a fact that is not in the window.
3. A second pass, by a person, fills a checklist: numbers match, names match, qualifications match, causal relation matches, and the main claim can be pointed at in the target. Either pass can reject the pair. A model may not be the second pass.
4. Store a rejected pair beside the attempt, with the checklist, and leave `training_cleared` false. Store an accepted pair only with `human_approved` true and the reviewer’s note.
5. Do not run a training job on this batch. Twenty to thirty reviewed pairs are a construction test. A later training decision needs its own registered experiment.

Local model paraphrases stay out of that file. The four rewrites above are the evidence that an unverified paraphrase is not a neutral source.
