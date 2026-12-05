# Automated evaluator calibration

The source text is one train-owned coverage row. Corruptions were created from that text. This is not a human-rating study, and it does not use the Qwen judge.

completion-assessment.v2 flags length, platform limits, and some unfinished endings. A false `finished` value is not evidence that it found the intended semantic defect. In this suite, the off-topic paragraph, the title without an answer, the promo, and the repetitive copy were marked unfinished because they fell under the blog length floor. The shuffled article was marked unfinished because the reversed ending was unpunctuated, not because the checker compared paragraph order. The altered dollar amount and the added contradiction both remained `finished: true`. The wrong-entity case was only 45 characters, so its unfinished flag is the length floor and does not test entity association.

| Case | Intended defect | completion v2 finished | Separate detector fires |
|---|---|---|---|
| authentic | False | True | True |
| truncated | True | False | True |
| off_topic | True | False | True |
| shuffled_paragraphs | True | False | True |
| repetitive | True | False | True |
| title_without_answer | True | False | True |
| unrelated_promo | True | False | True |
| altered_number | True | True | True |
| wrong_entity | True | False | False |
| contradiction | True | True | True |
| overlength_x | True | False | True |
| legitimate_fragment | False | True | True |

The legitimate rhetorical fragment is an authentic short post shape. completion-assessment.v2 can mark a grammatical short X post finished. That is the intended non-defect.

Repeatability: these checks are deterministic. Running them again on the same strings returns the same flags. That is not inter-rater reliability.

Qwen was not rerun. EXP-20261108-008 recorded that the earlier judge failed injection resistance, and no new calibration of that judge is included here.
