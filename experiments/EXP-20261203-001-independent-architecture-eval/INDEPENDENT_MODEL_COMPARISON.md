# Independent model comparison

Panel: `independent-20261203`, experiment EXP-20261203-001. Arms A, B, and C are the no-context generators. Each cell is one draft. Joint success means the draft is finished under completion-assessment.v2, inside the platform limit where one exists, and coded direct. Inclusive joint success also accepts a partial topic code. Style distance is the mean absolute z-score against the medium’s train profile. Lower is closer. These rows are not combined into one rank.

Topic codes are one agent-assisted reading. They are not independent human ratings. The X codes are the saved readings in `metrics/topic_reading_*.json`. LinkedIn was read in full. Blog codes use the opening and, for step 735, the close.

| Medium | Model | Finished | Platform | Direct | Joint | Inclusive joint | Style, all drafts | Style, finished only | Mean seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blog | Base | 17/30 | 30/30 | 24/30 | 14/30 | 17/30 | 2.016 | 1.925 (n=17) | 23.8 |
| Blog | Pass 2 | 21/30 | 30/30 | 19/30 | 13/30 | 20/30 | 0.638 | 0.556 (n=21) | 124.2 |
| Blog | Step 735 | 22/30 | 30/30 | 24/30 | 19/30 | 22/30 | 0.682 | 0.667 (n=22) | 51.5 |
| X | Base | 0/30 | 0/30 | 28/30 | 0/30 | 0/30 | 0.350 | no finished drafts | 11.6 |
| X | Pass 2 | 13/30 | 16/30 | 19/30 | 7/30 | 10/30 | 0.531 | 0.581 (n=13) | 8.5 |
| X | Step 735 | 26/30 | 30/30 | 25/30 | 23/30 | 25/30 | 0.702 | 0.704 (n=26) | 1.8 |
| LinkedIn | Base | 3/30 | 30/30 | 29/30 | 3/30 | 3/30 | 0.723 | 0.707 (n=3) | 11.3 |
| LinkedIn | Pass 2 | 13/30 | 23/30 | 25/30 | 10/30 | 13/30 | 0.538 | 0.485 (n=13) | 39.0 |
| LinkedIn | Step 735 | 20/30 | 29/30 | 23/30 | 17/30 | 18/30 | 0.754 | 0.595 (n=20) | 14.1 |

Blogs have no character cap, so platform compliance is 30/30 for every model. Base X drafts stopped on the end-of-sequence token and still ran about 1,000 to 2,000 characters, so the closer all-draft style number is not a usable X post.

## What is strongest on each medium

- Blogs: pass 2 is closest in style, on all drafts and on finished drafts. Step 735 has the higher joint count, 19/30 against 13/30. The paired test does not meet the confirmatory threshold. Base is far from the blog profile.
- X: step 735 is the only model with a high joint rate, 23/30, and it is inside 280 characters on 30/30. Pass 2 is 7/30. Base is 0/30.
- LinkedIn: step 735 has the higher joint count, 17/30 against 10/30 for pass 2 and 3/30 for base. Pass 2 is closer in style and exceeds 3,000 characters more often, 23/30 inside the limit against 29/30.

## The frozen route, left unchanged

The proposed route is pass 2 for conventional blogs and step 735 for X and LinkedIn, with no supplemental context. This comparison does not install it.

The independent X result supports sending X to step 735. The LinkedIn result points the same way on completion and joint success, and the opposite way on style. The blog result supports pass 2 on style and does not show a confirmatory joint-success advantage for either adapter. Using either adapter on every medium would give up a measured strength: pass 2’s blog style, or step 735’s X length and joint success.

Weaknesses that stay with the route: pass 2 blogs are slow, about two minutes each, and several hit the token ceiling. Step 735 blogs still miss the specific title on some recap posts. Step 735 LinkedIn is less close in style than pass 2. Base remains unusable for X length and weak on LinkedIn completion, despite often naming the topic.
