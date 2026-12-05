# Perspective dataset construction

The candidates come from the approved train split only. One family each. Eighty articles were stepped across the articles that contain an explicit recommendation cue, forty Dear SaaStr and forty conventional where the pool allowed. Each article contributed at most two sentences of 25 to 80 words.

The local base Llama 3.1 8B, greedy, wrote a second-person question, a stance, and a qualification. The supervised answer was never rewritten. It is the sentence copied from the article. GPT-4o was not used. Third-person APR paraphrases were not created. Multiple-choice distractors and style-transfer rewrites were not created.

A row was kept only when the model marked the support direct, the sentence is in the whitespace-normalized article, the question does not repeat an 8-gram or more than 45 percent of its content words from the sentence, and the stance and qualification use words from that sentence. “None stated” is the only qualification that may add no passage words. One passage per family. A question opening used more than eight times was capped.

That automated pass kept 43 of 104. The kept file is `SOURCE_BACKED_PERSPECTIVE_EXAMPLES.jsonl`. It is provisional. The inspection in `PERSPECTIVE_QUALITY_AUDIT.md` blocked training.
