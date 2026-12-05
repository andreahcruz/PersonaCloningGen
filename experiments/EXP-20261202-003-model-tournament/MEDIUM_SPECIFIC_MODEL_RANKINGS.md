# Medium-specific model rankings

Development panel only. Evaluator `completion-assessment.v2`. Style distance is medium-specific and lower means closer to the train profile for that medium. Lexical topic hits require one term from each registered group. They are not a semantic judge. There is no aggregate score. The direct chat template is the common interface. Pass 2 was also screened on the historical closeout template, which finished fewer drafts and put all four X posts over 280 characters. Confirmation used the direct template only.

Screen: 4 requests per medium, 10 adapters. Confirmation: 10 fresh requests per medium for pass 2, interleaved step 3632, epoch-2 step 1816, and DPO step 735. Extra seed: 3 of those confirmation subjects at seed+17. Task types: 2 Dear SaaStr, 2 openings, 2 continuations. One draft per cell unless the extra seed is named.

## Conventional blogs

| Checkpoint | Confirmation finished | Finished style | Topic hits | Extra-seed finished | Extra-seed style |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pass 2 | 9/10 | 0.639 | 10/10 | 3/3 | 0.602 |
| Epoch 2 step 1816 | 9/10 | 0.657 | 9/10 | 2/3 | 0.507 |
| Interleaved step 3632 | 7/10 | 0.681 | 8/10 | 1/3 | 0.636 |
| DPO step 735 | 6/10 | 0.605 | 8/10 | 3/3 | 0.720 |

Paired confirmation, n=10:

- Interleaved versus pass 2: interleaved-only finished 1, pass-2-only 3, both 6. Interleaved was closer on 1 of those 6.
- Epoch 2 versus pass 2: both finished the same 9. Epoch 2 was closer on 5 of 9. The style means are 0.657 and 0.639.
- DPO 735 versus pass 2: DPO-only finished 1, pass-2-only 4, both 5. DPO was closer on 3 of those 5.

Pass 2 is the blog writer on this panel. It finished as often as epoch 2, hit every confirmation topic, and was closer than interleaved on the paired finished drafts. Epoch 2 step 1816 is a tie on completion and is not a material style gain. The interleaved screen mean of 0.498 on 3 finished blogs did not recur. DPO 735 has the closest confirmation style among the blogs it finishes and finishes fewer of them. Its extra-seed style of 0.720 is farther than pass 2's 0.602.

Screen-only blog notes, n=4: coverage step 2724 finished 3 at style 0.620. Coverage step 363 finished all 4 at style 0.785, the farthest complete set. Joint step 120 finished 2, and one draft hit the token ceiling. Those checkpoints were not regenerated on the confirmation panel.

## Dear SaaStr, openings, and continuations

Style for these tasks uses the blog profile, so a short opening is expected to sit farther from a full-blog reference. n=2 each.

| Task | Pass 2 | Epoch 1816 | Interleaved 3632 | DPO 735 |
| --- | --- | --- | --- | --- |
| Dear SaaStr | 1/2, style 0.589 | 2/2, style 0.623 | 2/2, style 0.766 | 2/2, style 0.825 |
| Opening | 1/2, style 0.616 | 2/2, style 0.889 | 2/2, style 0.786 | 2/2, style 0.891 |
| Continuation | 2/2, style 0.680 | 1/2, style 0.945 | 1/2, style 1.193 | 1/2, style 1.191 |

All four can produce a Dear SaaStr reply and an opening. Pass 2 is closer when it finishes. Pass 2 is the only checkpoint that finished both continuations, and its continuation style is clearly closer. Blog performance does not establish continuation support for the other three.

## X

| Checkpoint | Confirmation finished | Inside 280 | Finished style | Topic hits | Extra-seed finished |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPO step 735 | 10/10 | 10/10 | 0.654 | 5/10 | 3/3, topic 1/3 |
| Interleaved step 3632 | 4/10 | 6/10 | 0.651 | 5/10 | 2/3, one over 280 |
| Pass 2 | 1/10 | 1/10 | 0.603 | 7/10 | 0/3, all over 280 |
| Epoch 2 step 1816 | 0/10 | 0/10 | none | 6/10 | 2/3, topic 0/3 |

DPO 735 is the X writer for length and completion. The other three fail the larger sample mainly by exceeding 280 characters. Epoch 2's extra-seed 2/3 does not overturn the 0/10 confirmation. Style means of the over-limit drafts are not ranked as wins. Joint step 120's screen style of 0.405 is in that category: 0 of 4 finished, all over 280.

DPO step 579 also finished 4 of 4 screen posts at style 0.641, against 0.643 for step 735. It was not confirmed because its blogs and LinkedIn posts finished only 2 of 4. The confirmation claim is about the four advanced checkpoints.

DPO 735's remaining X gap is topic adherence, about half the confirmation posts and 1 of 3 extra-seed posts. The second leadership seed missed after the first leadership seed hit. See the social-topic report.

## LinkedIn

| Checkpoint | Confirmation finished | Platform ok | Finished style | Topic hits | Extra-seed finished |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPO step 735 | 7/10 | 9/10 | 0.534 | 8/10 | 2/3, style 0.604 |
| Interleaved step 3632 | 6/10 | 6/10 | 0.543 | 8/10 | 3/3, style 0.528 |
| Pass 2 | 5/10 | 6/10 | 0.534 | 7/10 | 2/3, style 0.485 |
| Epoch 2 step 1816 | 4/10 | 8/10 | 0.537 | 9/10 | 1/3 |

Paired confirmation, DPO 735 versus pass 2: DPO-only finished 3, pass-2-only 1, both 4, DPO closer on 3 of 4. Finished style means are tied at 0.534. DPO 735 finishes more LinkedIn posts and stays inside 3,000 characters more often. The blind screen still found one retention draft that drifted to SaaStr sponsors. Completion is not the same as topic adherence.

DPO step 368 finished 0 of 4 screen LinkedIn posts and was not confirmed. DPO step 579 finished 2 of 4.

## Routing

A single adapter is not supported by these counts. Pass 2 leads conventional blogs and continuations. DPO step 735 leads X length and LinkedIn completion. Epoch 2 step 1816 ties pass 2 on blogs and does not hold X length. Interleaved step 3632 does not lead a medium once the confirmation panel is included. No adapter was installed. Pass 2 remains the operational checkpoint until a later decision says otherwise.
