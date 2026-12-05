# Campaign results

Pass 2 stays the operational writer. No adapter was installed.

## What was run

Branch A. The same 14,525 DEC-044 rows, one visit, 3,490,389 supervised tokens, token-mean loss, batch 4, sequence 2,048, cosine 2e-5 to 2e-6. The only change was the audited interleaved order. Epoch 1 step time was 7,700 seconds. Peak reserved memory was 13,790 MiB.

A second epoch used a fresh AdamW and a 5e-6 peak, cosine to 1e-6, on the same rows. Step time 7,673 seconds.

Improved DPO used 735 packed pairs of 740 constructed, beta 0.1, learning rate 5e-7, starting from interleaved step 3632. Training took 1,857 seconds.

## Matched screen

Evaluator `completion-assessment.v2`. The installed scorer does not apply the old X punctuation rejection. v1 is not in the file.

| Checkpoint | Blog style mean | Blogs finished | X characters | LinkedIn |
| --- | ---: | --- | --- | --- |
| Coverage 3632 | 0.726 | 2 of 2 | 175, finished | 357 words, finished |
| Interleaved 3632 | 0.602 | 2 of 2 | 182, finished, style 0.521 | 732 words, over the 3,000-character limit |
| Epoch 2 final | 0.784 | 2 of 2 | 174, finished | 340 words, finished, off the requested topic |
| Improved DPO 735 | 0.606 | 2 of 2 | 157, finished, style 0.555 | 105 words, finished |

The interleaved founder-led blog was the closest single blog draft, style 0.496, and stayed on founders selling. DPO's founder-led blog moved toward hiring a VP. DPO's LinkedIn draft stayed inside the platform limit. The second epoch did not beat the first interleaved checkpoint.

## Architecture

FT-only was the strongest setting on this screen. The full stack fit in 362 to 485 prompt tokens and made the DPO drafts worse. Guidance brought the interleaved LinkedIn draft under the character limit and left the SaaStr AI subject in place. Dense retrieval, LightRAG, and the PersonaRAG rewrite-and-rerank did not give a consistent gain. LightRAG had no training pairs. The shipped PersonaRAG profile path is missing; the rerank used a mapped `data/persona_profile.json`.

## Grounded probe

On DPO step 735, one of four synthetic prompts passed. The fact blog contained $9.4 million and 28 customers. The counterfactual blog missed $16.8 million. The missing-count prompt did not say the count was not provided. The X fact post missed $9.4 million. This is not a grounded-writing pass. The base model was not rerun. DEC-043 remains the last comparison in which the base model passed and the persona adapters passed 0 of 6.
