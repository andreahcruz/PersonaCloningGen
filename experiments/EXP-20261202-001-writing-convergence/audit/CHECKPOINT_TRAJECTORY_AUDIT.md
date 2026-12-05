# Checkpoint trajectory

Panel: two blogs (founder-led sales, VP quota), one X post, and one LinkedIn post. Same seeds as the earlier trajectory screen. Total limit 4,096. Temperature 0.7, top-p 0.9, repetition penalty 1.15. Style distance is lower when closer to the train-only profile for that medium. Do not compare a blog distance with an X distance.

The scorer in the repository is `completion-assessment.v2`. The request named v1. v1 was overwritten when the X punctuation exception was added. On this panel every new draft is punctuated and finished, so v1 and v2 agree on these eight drafts. The known disagreement is an unpunctuated X post: the joint step-120 X draft was unfinished under v1 and finished under v2. Scores below are v2.

Steps 363 and 2,724 were generated for this audit. The other cells are the cached trajectory generations. This is a four-prompt development screen. Small differences are not a ranking.

| Checkpoint | Blog style mean | Blogs finished | X characters | X style | LinkedIn words | LinkedIn style |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Pass 2 | 0.791 | 3 of 3 on the earlier three-blog screen | 717 | — | over the platform limit | — |
| Joint 120 | 0.620 | 2 of 2 | 104 | 0.703 | hit the ceiling | 0.531 |
| Coverage 363 | 0.590 | 2 of 2 | 139 | 0.666 | 483 | 0.487 |
| Coverage 908 | 0.634 | 1 of 2 | 190 | 0.612 | 168 | 0.485 |
| Coverage 1816 | 0.773 | 1 of 2 | 158 | 0.571 | 54 | 0.920 |
| Coverage 2724 | 0.593 | 2 of 2 | 206 | 0.638 | 91 | 0.771 |
| Coverage 3632 | 0.726 | 2 of 2 | 175 | 0.584 | 357 | 0.495 |
| DPO 579 | 0.577 | 2 of 2 | 114 | 0.705 | 51 | 1.047 |

Topic notes, from the opening of each draft:

- Step 363 blog on founder-led sales turns toward hiring VPs. The VP-quota blog turns toward revenue-team structure. The X draft is about hiring a first VP of Sales. The LinkedIn draft compares a CEO who closes with a VP of Sales.
- Step 2724 founder-led-sales blog stays on founders selling. The VP-quota blog asks the quota question directly and uses a Dear SaaStr opening. The X draft quotes a founder line and then promotes a conference. The LinkedIn draft compares hiring VPs with training the existing team.
- Step 3632 kept both blogs on their subjects. Its LinkedIn draft was about hiring VPs. DPO 579 kept both blogs finished and closer on style, and its LinkedIn draft was 51 words and off the requested subject.

The early coverage checkpoint and the late DPO checkpoint can each look good on two blogs. They do not look the same on LinkedIn. The screen is too small to choose a winner. It is large enough to refuse a claim that later steps dominate earlier steps on every medium.

Pass 2 remains the operational writer. None of these checkpoints is promoted.
