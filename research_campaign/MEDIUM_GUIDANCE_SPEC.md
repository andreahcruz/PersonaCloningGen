# Medium guidance

The callable surface is `host_finetune.medium_guidance`.

`profile_fields(medium)` keeps voice, format, perspective, measured evidence, provenance, and the platform character limit as separate fields. `assemble(...)` is the only text that enters a prompt. `enabled=False` returns an empty string. `style` and `format_guidance` can be omitted independently. Perspective text is inserted only when the caller passes a sourced note, under the label `Supplied position for this subject`.

Measured counts stay in `evidence`. They are not copied into the prompt, so a draft cannot satisfy the profile by echoing a median. Platform limits are checked by `validate_output`: 280 characters for X and 3000 for LinkedIn. A ceiling hit, a dangling function word, or an under-length draft is incomplete. X does not require terminal punctuation, because only about 29 percent of the train-owned X posts end with it.

## What the sentences are based on

The sentences are compressed from the train-exposure profiles in `research_campaign/MEDIUM_PROFILES.json`.

| Medium | Profile | n | Prompt consequence |
|---|---|---:|---|
| Blog | `train_blog_conventional` | 1,419 | Long post, rare headings, occasional list, uncommon question opening |
| Dear SaaStr | `train_blog_dear_saastr` | 159 | Opens from the question, shorter than a conventional blog |
| Q&A | `train_blog_qa` | 22 | Question stays visible. The sample is small |
| Opening | `train_blog_opening` | 800 | Opening section only |
| Continuation | `train_blog_continuation` | 600 | Continue, do not restart |
| X | `train_x` | 700 | One or two sentences, hard 280-character limit |
| LinkedIn | `train_linkedin` | 300 | Mid-length, hard 3000-character limit, lists uncommon |

## What was left out

`data/persona_profile.json` was not used. Its May 2026 build mixes blogs, LinkedIn, X, and YouTube transcripts, and it has no sourced belief field. No author position is inserted unless a caller supplies one. This campaign's dataset does not supply one. Inferred opinions are not labeled as verified beliefs.

PersonaRAG is not this interface. The local `persona_pipeline/jobs/persona_rag.py` file is a vocabulary rerank, and the paper's agent loop was not implemented or scored here.
