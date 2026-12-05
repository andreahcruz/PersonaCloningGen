# Pipeline hyperparameter registry

These knobs are recorded for a later architecture search. This closeout does not search them.

| Parameter | Current recorded value | Later range is not authorized yet |
|---|---|---|
| Retrieval chunk size | not retuned | leave at the existing train-only index |
| Retrieval chunk overlap | not retuned | leave at the existing index |
| Retrieval top-k | dense smoke used the existing excerpt wrapper, not a new top-k | do not sweep |
| Reranking | off | do not add a reranker in this phase |
| Retrieval context budget | must leave room inside the measured 4,096-token reliable prefill | set when retrieval is tested |
| Dense versus sparse weight | not combined | do not tune |
| Graph retrieval depth | LightRAG was not queried | do not tune |
| Context compression | off | do not add |
| Persona profile length | existing `summarize_persona` text | do not rewrite the profile |
| Format profile length | concise smoke note; the YAML spec remains a separate unvalidated renderer | do not retune targets |
| Prompt placement | original instruction first, supplement after a blank line, one user turn | do not move the instruction |
| Inference batch size | 1 | the batch probe was not valid, so do not raise it |
| Output ceiling | 4,096 new tokens after the capacity audit | do not raise it to 8,192 or 131,072 for production |
| Decoding | temperature 0.7, top-p 0.9, repetition penalty 1.15 unless the bounded comparison replaces it | no top-k, beam, or minimum-length search |

The registry is a list of deferred controls. It is not permission to run the search.
