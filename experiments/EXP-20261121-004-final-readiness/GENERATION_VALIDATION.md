# Generation validation

Defaults were not edited. Temperature 0.7, top-p 0.9, repetition penalty 1.15, retrieval off, persona off, format specification off, one-line blog prompt, October cap 768 unless the caller sets production.

## New prompts used here

Neither prompt is a frozen-test title. The audit did not print those titles, and these sentences were written for the demo.

| Prompt | Path | Budget | Stop | Text returned |
|---|---|---|---|---|
| A renewal clause belongs in the first enterprise contract | Streamlit `AppTest` and `POST /generate` | October 768 | EOS in the API record | 2,094 characters on both the AppTest markdown and the API draft |
| Usage-based pricing needs a floor before the first enterprise deal | `POST /generate` with `budget=production`, seed 250 | 2008 | EOS | 7,281 characters |

The API draft is the full decoded string in the JSON file. Nothing in the response schema clips it to a preview. The AppTest record stores the full markdown. This session did not prove that a graphical browser widget scrolls the entire article, because the graphical session did not generate one.

## Seed and length

Seed reproducibility for token ids was measured in `EXP-20261121-003`: a seed-250 repeat matched, and the October 768 run of that earlier RevOps prompt was the token prefix of the production run. This task did not repeat that pair. It did show that an explicit production request stops on EOS at 7,281 characters rather than being cut to the October draft of a different topic.

EOS and length remain distinct fields. The API blog and production calls both returned `stop_reason` `eos`. The earlier X smoke in EXP-20261121-003 returned length at the 160 cap. That X file was not regenerated.

## GPU and memory

The production API call ran about 268 seconds on the same RTX 5070 Ti used for the earlier smoke. This task did not sample `nvidia-smi` during the call. The earlier peak, 8598 MiB of 16303, is still the measured figure. The process completed and returned the draft, so the run fit the card. A new peak was not recorded.

## Formats

| Medium | This task | Earlier smoke | How to describe it |
|---|---|---|---|
| Blog | Complete October and production drafts through the application backend | Four production EOS blogs in EXP-20261121-003 | Technically executable, complete under the selected cap, and the format the October research scored |
| LinkedIn | Not regenerated | 135 tokens, EOS, status `scored_completion_not_validated` | Executable. Not a validated topic-specific LinkedIn model |
| X | Not regenerated | 160 tokens, stopped for length, `scored_length_not_validated` | Executable. The saved draft is cut by the cap. Not validated topic-specific writing |
| YouTube script | API 502 before generation | `DemoError` in the unit tests | Unsupported on checkpoint 250 |

Social training prompts remain the generic strings recorded in `FORMAT_READINESS.md`. Generating text is not scientific validation of those media.
