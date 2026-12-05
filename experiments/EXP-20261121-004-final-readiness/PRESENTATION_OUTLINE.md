# Presentation outline

This is a talk outline. It does not replace `docs/final_report_support/14_presentation_outline.md` and it is not a slide file.

## Slides

1. Task. Author-persona blog generation for Jason Lemkin, scored with the existing style and perspective distances. No accuracy or F1 claim, because the labels are not class labels.
2. Selected system. Llama 3.1 8B Instruct, checkpoint 250, hash `11af8df6…e6ed`, retrieval off, one-line prompt.
3. What was trained. 250-step multitask QLoRA. Show the visit counts: 1,600 articles, 800 openings, 600 continuations, 300 LinkedIn, 700 X. Say the social instructions were generic.
4. Base versus adapter. Use the `EXP-20261119-001` retrieval-off numbers. Checkpoint 250 screening style 0.692, confirmation 0.723. The base model was farther.
5. What did not replace it. One table: step 215 failed the 0.05 rule; step 429 style +0.013 [−0.065, 0.102]; full-coverage social style +0.245 [+0.188, +0.305]; dense notes worse for every adapter; title-frame reverse instruction not a body-argument method; StyleVector helped the base model and not enough on checkpoint 250 to confirm.
6. Live or saved generation. Prefer a new October blog. If the click fails, show `raw/streamlit_apptest.json` or `raw/api_blog.json` and say which one it is.
7. Budgets. October 768 is the benchmark default. Production 2008 is explicit. The unused final test file stores 2008 and has not been run.
8. Optional paths, all off. Dense 21,193 and the measured style penalty. LightRAG 2,713 completed of 13,140 eligible. F-REL is a different architecture.
9. Application limits. Streamlit script works. Graphical click was not completed. Ollama returns an error when `lemkin_content` is missing and does not pretend to be checkpoint 250. LinkedIn and X generate and are not validated topic-specific models.
10. What is left. Authorized test run, slides and screenshots, and no training until a data file is actually cleared.

## Spoken limits

Do not say checkpoint 250 is the best possible model. Do not say a retrieval hit improved the writing. Do not say the browser demo in this session produced the saved AppTest article.
