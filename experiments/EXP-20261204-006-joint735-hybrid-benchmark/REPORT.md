# Joint735 Hybrid on the independent 90

The arm is Joint735 with the approved hybrid recipe and `production-contract.v1`. The prompts are the existing `independent-20261203` manifest: 30 blog, 30 LinkedIn, and 30 X. No new prompt set was built. The October gold file and the protected URL reserve were exclusion keys for retrieval, not generation prompts.

The four arms use the same user requests. Base, DPO Pass 2, and Joint735 standalone keep the historical no-context generations from EXP-20261203-001. Joint735 Hybrid was generated again. It adds the medium line, the 2,560 / 768 / 256 ceilings, and, on blogs only, dense train-only evidence plus one style exemplar. A difference on this page is the whole pipeline. It is not a retrieval effect by itself. No significance test is claimed.

## Contract check

Tokenization was checked on all 108 prompts before the model was loaded. Every prompt had one beginning-of-sequence token, id 128000. The longest prompt was 642 tokens. The 4,096 limit did not reduce any output budget, and the 240-word evidence cap did not truncate a kept passage. Social system text is only the medium line. Blog system text has the style exemplar, the evidence, and `Medium: blog.` Persona guidance, detailed format guidance, and LightRAG are off.

The adapter directory hash is `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`. The weight hash is `9eff5be2ab6ad84a0ae1a48bf853dd3ac210873a10a059ffe3cd30271d09af23`. Weights were not modified. All 90 benchmark drafts recorded one BOS token. Eighty-nine ended on an end-of-sequence token. One LinkedIn draft hit the 768-token ceiling.

Generation of the 90 took 1,978 seconds of sampling and about 1,993 seconds of wall clock, including the model load. That is inside the planned window. The 18 Northwind drafts were then generated in the same contract, in a second process, and are not part of the table below.

## How to read the metrics

`semantic_joint.v1` is a finished draft under `completion-assessment.v2`, inside the platform character limit, and topic code direct. `lexical_joint.v1` is diagnostic. It is inapplicable when the request has fewer than two eligible content words. Ten of the thirty X requests are "AI adoption" and fail that bar, so lexical joint is 0 for every X arm, including the historical 23/30 semantic result.

Style and perspective are mean absolute z-scores. Lower is closer to the named profile. The 2026-12-01 profiles and the first-300 admitted-train profiles are separate columns. They are not interchangeable. The recomputed 2026-12-01 style distance on historical Joint735 X matches the stored historical number.

Topic codes for the new drafts are one reading in this session. The historical codes are the EXP-20261203-001 agent-assisted reading. A blinded 12-draft check, mixing new and historical Joint735 drafts, agreed on 11. The miss was the historical ICONIQ blog: this session coded it partial, and the earlier reader coded it direct. The new codes were not edited after that check. Blog and LinkedIn completion counts below do not depend on that reading.

Author train lengths, recomputed here from admitted train bodies: blog n=1,642, median 742 words and 4,065 characters; LinkedIn n=458, median 128 words and 673 characters; X n=8,741, median 23 words and 127 characters.

## Blog

| Arm | Semantic joint | Direct | Finished | Style, 2026-12-01 | Style, first 300 | Perspective, 2026-12-01 | Perspective, first 300 | Median words | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 8B | 14/30 | 24 | 17 | 2.016 | 3.477 | 1.079 | 1.119 | 455 | 23.8 |
| DPO Pass 2 | 13/30 | 19 | 21 | 0.638 | 0.836 | 0.515 | 0.694 | 1,341 | 124.2 |
| Joint735 standalone | 19/30 | 24 | 22 | 0.682 | 0.992 | 0.593 | 0.880 | 534 | 51.5 |
| Joint735 Hybrid | 12/30 | 22 | 18 | 0.735 | 1.040 | 0.671 | 0.878 | 547 | 51.4 |

Hybrid blogs also spent a mean 0.14 seconds on retrieval. Eight-word copies of the evidence or the style exemplar: 0. Repetition: 0. The 12 unfinished hybrid blogs are long enough. They fail the closing rule: a colon lead-in, an unpunctuated last line, a title line, or an unclosed parenthesis. Median length stays near standalone Joint735 and well below Pass 2, and below the author median of 742 words.

## LinkedIn

| Arm | Semantic joint | Direct | Finished | Inside 3,000 | Style, 2026-12-01 | Style, first 300 | Perspective, 2026-12-01 | Median characters | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 8B | 3/30 | 29 | 3 | 30 | 0.723 | 0.719 | 0.609 | 1,586 | 11.3 |
| DPO Pass 2 | 10/30 | 25 | 13 | 23 | 0.538 | 0.538 | 0.485 | 1,214 | 39.0 |
| Joint735 standalone | 17/30 | 23 | 20 | 29 | 0.754 | 0.754 | 0.754 | 691 | 14.1 |
| Joint735 Hybrid | 13/30 | 24 | 16 | 29 | 0.793 | 0.798 | 0.740 | 612 | 12.8 |

The one platform miss is `linkedin-2987816`, 3,181 characters, stopped by the 768-token ceiling. The same seed was already over 3,000 characters in the historical standalone arm, which had no 768 cap. The other unfinished hybrid posts are inside the limit and fail on a short draft or a broken last line. Author median length is 673 characters. Hybrid's median is 612.

Eighteen of the thirty LinkedIn prompts are the wording "AI adoption." Hybrid semantic joint on that wording is 8/18. Standalone is 13/18. The other seven wordings have one to four rows each.

## X

| Arm | Semantic joint | Direct | Finished | Inside 280 | Style, 2026-12-01 | Style, first 300 | Perspective, 2026-12-01 | Median characters | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 8B | 0/30 | 28 | 0 | 0 | 0.350 | 0.361 | 0.394 | 1,446 | 11.6 |
| DPO Pass 2 | 7/30 | 19 | 13 | 16 | 0.531 | 0.633 | 0.423 | 279 | 8.5 |
| Joint735 standalone | 23/30 | 25 | 26 | 30 | 0.702 | 0.893 | 0.896 | 98 | 1.84 |
| Joint735 Hybrid | 26/30 | 27 | 29 | 30 | 0.707 | 0.899 | 0.829 | 94 | 1.77 |

No hybrid X draft exceeded 280 characters. The longest is 185. The token ceiling of 256 was not reached. The four drafts that are not semantic joint successes are a dangling fundraising line at 66 characters, a team-morale post on a sales-leadership request, an investment title on an AI-adoption request, and a Cloudinary growth title that does not mention AI.

By wording, hybrid versus standalone semantic joint: AI adoption 8/10 versus 7/10, startup hiring 5/5 versus 5/5, startup fundraising 5/6 versus 4/6, sales leadership 3/4 versus 3/4, startup competition 2/2 versus 1/2, startup investors 2/2 versus 2/2, outbound sales 1/1 versus 1/1. Seven wordings cover the thirty rows. Author median length is 127 characters. Both Joint735 arms sit a little under that.

This is the corrected contract as a whole. The medium line and the ceilings also changed. On these thirty X drafts the ceiling did not bind, so it cannot explain the character counts. The comparison still is not an isolated beginning-of-sequence experiment.

## Grounding

Retrieval-off arms are not given a grounding score of zero. They had no evidence block.

For the 30 hybrid blogs, mean evidence-word overlap is 20. Twenty-six drafts contain at least one quantity that is in neither the request nor the retrieved evidence. Four do not. No draft copies eight consecutive words from the evidence or the style exemplar. The numeric tool's list is not a hallucination label.

A reading of the drafts against the retrieved leads:

- Three main claims are supported by the retrieved passage: deployment experts versus customer success, system of record versus growth, and the Gartner 2026 spending revision.
- Six drafts are on the same story and add or change quantities.
- Eighteen retrieved passages do not carry the requested story. Pylon is the clearest case: the passage is a news-feed note, and the draft is a product description with no extra quantity for the tool to flag.
- Three drafts conflict with the retrieved lead. The NVIDIA passage is a trillion-dollar forecast the market yawned at; the draft says Jensen Huang resigned. The Palantir lead gives commercial growth of 93 percent; the draft says 32 percent. The GitLab lead is a company still accelerating around $400 million ARR; the draft describes a slower company near $1.1 billion.

Dense retrieval did not turn this blog panel into a grounded panel. It also did not raise completion above context-free Joint735.

## Northwind, separate from the 90

The earlier 18-prompt check in EXP-20261204-004 used the double-BOS path. Those counts stay there. In short, on that path C00 and C06 blogs carried both ARR figures and both growth rates; team size was less reliable; X carried neither ARR figure. Using the planted figure did not stop invented numbers, and retrieved Lemkin text was not support for Northwind.

The same 18 requests were regenerated here under `production-contract.v1`, with blog dense-plus-style and social medium lines only. Seeds were assigned before generation. Results, not merged into the 90:

| Medium | Planted figure present | Opposite figure present | Finished | Any quantity outside the planted fact |
| --- | ---: | ---: | ---: | ---: |
| Blog | 5/6 | 1/6 | 2/6 | 6/6 |
| LinkedIn | 3/6 | 0/6 | 4/6 | 5/6 |
| X | 3/6 | 0/6 | 5/6 | 4/6 |

The blog miss is the sales team of 30, and that draft uses 3 instead. Both 65 percent posts on LinkedIn and X omit 65 percent. The X post for the team of 30 is 376 characters, over 280. Every blog still adds quantities the planted sentence does not contain. Blog retrieval remains other Lemkin writing. It is not evidence for Northwind.

## Answers

1. Hybrid is the same family as context-free Joint735, not a return to Base or Pass 2. On X it is at least as usable as standalone. On LinkedIn it is a step below standalone and still well above Base and Pass 2 on the joint gate. On blogs it finishes fewer posts than standalone and does not pick up Pass 2's closer style. Pass 2's blog style is closer and the posts are much longer.

2. Dense retrieval plus one style exemplar does not improve blog completion or semantic joint on this matched benchmark. Finished posts are 18/30 against 22/30 for context-free Joint735. The misses are closing lines, not short drafts.

3. Style and perspective stay near standalone Joint735 and move slightly farther on the 2026-12-01 blog profile. They do not reach Pass 2. Grounding is mixed: a few passages match the request, most do not, and extra quantities remain common. Length stays near standalone. Retrieval adds about 0.14 seconds. Blog generation stays about 51 seconds.

4. LinkedIn with only the medium line remains competitive with the historical Joint735 arm. Semantic joint is 13/30 against 17/30, finished is 16/30 against 20/30, and 29/30 stay inside 3,000 characters. It is ahead of Base (3/30) and Pass 2 (10/30). The gap versus standalone is completion, concentrated on the repeated "AI adoption" wording.

5. X recovers the previously observed usability. Semantic joint is 26/30 against the historical 23/30, with 30/30 inside 280 characters and style distances that match standalone on both profiles. The result is comparable. It is not a claim that the beginning-of-sequence correction alone caused it.

6. On the 90, the only character-limit failure is one LinkedIn draft at 3,181 characters. No X draft fails 280. Several X and LinkedIn drafts are still unfinished because the last line dangles or the post is under the word floor. Those are completion failures inside the limit.

7. The corrected contract preserves the Joint735 distance profile. X style is 0.707 against 0.702 for standalone on the 2026-12-01 profile, and 0.899 against 0.893 on the first-300 profile. Base is numerically closer on X and fails every platform and completion gate. The contract did not trade the Joint735 voice for the base voice.

8. Blog retrieval does not show a grounding gain that would explain the posts, and it does not improve completion. Three of thirty main claims line up with the retrieved lead. Twenty-six of thirty add a quantity the request and the evidence do not contain. Evidence-word overlap is not that judgment.

9. What the completed runs can support: Joint735, with or without the blog context recipe, is the arm that writes short X posts inside 280 characters and medium-length LinkedIn posts. Base does not. Pass 2 is closer on some style columns and fails the X and LinkedIn limits more often. The blog context recipe selected from the earlier development panel does not improve this 90-prompt blog comparison. Persona profile, LightRAG, and detailed format stayed off, as specified. No new weights were trained.

10. The social half of the benchmark is seven X wordings and eight LinkedIn wordings, with "AI adoption" repeated 10 and 18 times. Blog titles are unique, and the topic reading is a different person from the historical reading. Hybrid also uses a different generation contract. October models, checkpoint 250, DPO Pass 1, and interleaved step 3632 do not have a matching 90-prompt artifact and are not in the table. None of the gaps above is a significance claim.

11. A small additional panel of distinct user requests would be required before a stronger generalization claim. This experiment does not build one. The protected URL reserve stays unscored.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/prepare_context.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/verify_tokens.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/generate.py benchmark
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/generate.py northwind
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/score.py join
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/score_northwind.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-006-joint735-hybrid-benchmark/config/build_dashboard.py
```

`score.py join` reads `metrics/topic_codes.json`. The historical raw generations were not rewritten. The comparison page is `ARCHITECTURE_COMPARISON.html`.
