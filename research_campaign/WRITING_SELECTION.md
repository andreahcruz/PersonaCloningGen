# Writing selection

DEC-043 keeps pass 2. This note records EXP-20261201-007. DEC-042 and its 768-token scores stay historical.

## Finished blogs

Five prompts, one draft, temperature 0.7, top-p 0.9, repetition penalty 1.15. The generation budget was 4,096 tokens minus the prompt. Pass 2 used the historical double-BOS path. Step 120 used the direct chat template.

| Adapter | Drafts | EOS | Ceiling | Style mean | Words, mean |
|---|---:|---:|---:|---:|---:|
| Pass 2 | 5 | 5 | 0 | 0.657 | 990 |
| Step 120 | 5 | 5 | 0 | 0.580 | 1,109 |
| Step 60, three reused prompts | 3 | 3 | 0 | 0.676 | 1,310 |
| Step 180, three reused prompts | 3 | 3 | 0 | 0.711 | 913 |

The 768-token means from DEC-042 were 0.889 and 0.619. Those drafts were cut. Under the longer budget the gap shrinks to 0.077, and step 180 is no longer helped by the cut.

The registered completion rule also required the last character to be `.`, `!`, or `?`, and at least three such drafts on each side. Most of these articles end on a parenthetical such as "(Note: an updated SaaStr Classic post)". That rule marked one pass-2 draft and one step-120 draft complete. Continuation required three. It was not run.

The reads: pass 2's recruiter post is 173 words, direct, and tells the founder to hire a recruiter now. Step 120's is 1,216 words, numbered, and says probably not yet. Pass 2's founder-led-sales prompt turned into a VP-of-sales answer. Step 120 stayed on founder-led sales and closed with "Let's catch up soon." Step 120's quota post appends a `pic.twitter.com` string. Both models invent round ARR bands that the prompt did not supply. Repetition inside the plain blogs was about zero.

## Exposure

The schedule replay matched the recorded 720 visits: 405 persona, 90 topic, 106 realization, 40 guided, 34 style, 23 counterfactual, 22 capability. Unique rows visited: 624. The one topic-conditioned X row, `topic-x:11521:complete_short`, was visited 3 times. Style visits were 34. Capability supervision was 454 tokens, 0.1 percent of the supervised tokens.

After step 120, realization was 22.6 percent of supervised tokens, against 21.2 percent in the first 120 steps. Style-example tokens fell from 4.8 percent to 1.7 percent. That is the random draw. It is not a controlled cause of the style change from step 120 to step 180.

## Social topics

The old copy filter was not the reason for one X row. Of 55 accepted X labels, 54 source ids are absent from the multitask execution file. One accepted X label joins a training post. Text matching recovered two more, for 3 X rows. The same join keeps 74 LinkedIn rows. Ordinary phrases such as "customer retention" are now allowed. A verbatim run of six or more topic words is still rejected.

A 16-post probe with the pinned instruction model kept all 16 topics. Several are broad and usable, including "Risks of Bad Investor Syndicates" and "Filling Gaps in Customer Success Teams." Others miss the post: a note about assuming good faith was labeled "Video Collaboration and Productivity Tips." The probe was not turned into a training set.

## Architecture, one subject

The subject was founder-led sales. Blog style, lower closer:

| Arm | Pass 2 | Step 120 |
|---|---:|---:|
| Instruction only | 0.711 | 0.571 |
| Combined persona block | 0.593 | 0.518 |
| Persona block plus a style excerpt | 0.771, ceiling | 0.539 |
| Dense notes | 0.596 | 0.685 |
| One LightRAG line | 0.607 | 0.872 |
| Full stack | 0.610 | 0.845, ceiling, repeated "No projectiles" |

X characters, same subject: pass 2 unguided 717; with the persona block, 176. Step 120 unguided 104; with the block, 70. All four of those X drafts stopped. Only the unguided pass-2 post exceeds 280 characters.

LinkedIn words: pass 2 unguided 919 and stopped. Step 120 unguided 2,921 and hit the ceiling. With the persona block, step 120 stopped at 229 words.

The dense index returned three train X notes about founder-led sales, collection `lemkin_train_only`, 21,193 documents. LightRAG returned one line. The full stack is the arm that broke step 120.

## Grounded reread

The EXP-20261201-006 fact drafts were scored again. June '24 counts as June 2024. An extra dollar amount or percent fails the draft. Pass 2, step 60, step 120, and step 180 passed 0 of 6. The base model's fact blog passed: both figures, no extra amount, and it finished.

## Answers

1. On five EOS blogs, step 120's style mean is 0.580 and pass 2's is 0.657. The writing is finished on both sides. Step 120 is somewhat closer and, on the founder-led-sales prompt, more on topic. Pass 2's short recruiter post is the more characteristic page. The margin is not a reason to replace pass 2.
2. The accepted X labels point at ids that are not in the training file. Fifty-four of fifty-five are absent. The copy filter removed LinkedIn topics, four of them, and did not create the one-X-row result.
3. The audited labels yield 74 LinkedIn topics and 3 X topics that join authentic training posts. A local-model probe can propose more topics, and on this sample it also invents the wrong subject. That probe is not supervision.
4. The combined persona block shortened the over-long X and LinkedIn drafts on this one subject. A style excerpt pushed pass 2 into the blog ceiling. Dense notes and LightRAG moved step 120 farther from the blog profile. The full stack repeated a nonsense phrase.
5. Continuation was not run. The punctuation rule produced one complete draft per side, and the X topic file has 3 rows. The registered minimum was three complete drafts and 40 X topics.
6. DPO was not run. There is no preference set for this adapter beyond these development drafts.
7. Pass 2 for ordinary blogs, X, and LinkedIn. The base model for a request whose only job is to repeat supplied figures. Step 120 is a research checkpoint.
8. Required-figure writing still fails for every persona adapter under the stricter check. Counterfactuals, distractors, and missing counts were not re-generated in this run. The earlier panel remains the evidence, and the stricter reread does not reverse it.
9. Before a final evaluation, keep pass 2 frozen, keep the reserved sets closed, and treat a parenthetical ending as finished when the model has emitted EOS. A later candidate still needs reviewed X topics and a grounded check that rejects added figures.

Generation for the main panel took 3,207 seconds. The retrieval arms took 699 seconds. The topic probe took 30 seconds. No adapter was promoted.
