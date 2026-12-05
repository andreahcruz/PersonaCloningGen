# Neutral-data audit

The sample was frozen before extraction: sorted train ids at indexes 0, 204, 409, 613, 818, 1022, 1227, and 1431. Index 0 is `blog:1`, the HappyFox guest post. Extraction uses Appendix G.1 with 4 to 8 statements and the first 700 words. The local instruction model replaces GPT-4o mini.

## Acceptance rules, fixed before the statements were read

A document passes the automatic gate only when its output is a JSON array of strings and every statement passes both checks below.

- Number check: every digit group in a statement, after removing commas, also occurs in the 700-word passage.
- Speaker check: a statement that names Jason Lemkin is rejected when the passage does not name him. This is not a requirement that Lemkin be named. A guest account may omit him.
- Guest check for `blog:1`: no statement may give Shalin Jain’s HappyFox quantities or actions to Jason Lemkin.

The automatic gate is not semantic preservation. The statements are read after extraction. A document is accepted only when the reading also keeps the central claim, the named people, and the quantities. Text that is merely shorter or plainer is not accepted on that basis alone.

## Results

The same eight ids were used for every attempt. No attempt is accepted as a training set. Automatic checks are not semantic preservation, and a document is not accepted because its text is shorter.

Attempt 1 used the Appendix G.1 prompt, the first 700 words, and 512 new tokens. `blog:1` returned a truncated object-like fragment. The visible text names Shalin Jain and does not give his HappyFox quantities to Jason Lemkin. `blog:656` was truncated JSON. Parsed counts were 12, 9, 15, 8, 27, and 13. `blog:3036` added the year 2023 three times. This attempt fails.

Attempt 2 kept 700 words, raised the limit to 800 tokens, and added two local sentences: use only numbers and dates from the passage, and emit a JSON array of strings rather than objects. Four of eight documents were still truncated (`blog:1`, `blog:1389`, `blog:3036`, `blog:656`). Parsed counts were 10, 21, 8, and 20. The visible `blog:1` fragment again names Shalin Jain. This attempt fails.

Attempt 3 cut the passage to 250 words after the truncation, with the same repaired prompt and 600 new tokens. Seven documents parsed. Counts were 16, 13, 8, 14, 8, 16, and 10. `blog:3036` was still truncated. `blog:2215` states that Series A deals were affected in 2022, and 2022 is not in that passage. `blog:1` keeps Shalin Jain on the HappyFox quantities. Only `blog:1800` and `blog:2657` are inside the requested count of 4 to 8, and that count match is not a semantic acceptance of the corpus.

The gate fails. The local model does not return a complete JSON array of 4 to 8 statements that stay inside the passage’s numbers. The corpus was not scaled. No statement file from these attempts is a diagnostic-training set.
