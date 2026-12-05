# Proposed topic-conditioned SFT

This is a design for a later experiment. It was not launched. Checkpoint 250 remains the retained adapter.

## Why this is the proposed next run

On the October 2026 benchmark, retrieval off, checkpoint 250's topic-to-document SFT is closer in style and perspective than the unmodified instruct model, the blog-only raw-text adapter, and the mixed-format raw-text adapter. Both raw-text adapters kept task adherence, format compliance, and a zero copy-failure count, and both moved pooled style distance the wrong way. The 24-pair preference pilot did not produce usable DPO pairs.

The untested option with the strongest link to a measured gain is therefore more topic-conditioned supervision, using labels that already exist.

## Candidate policy

Use `config/label_candidates.jsonl` from this experiment. It has 205 train-owned social documents.

- Audited suitable rows have no disclosed-noise flag. The fresh audit supplies 95 of the suitable identities. The merged tier also includes EXP-20261115-007 known cases that were not bad topics, which is why the tier count is 103.
- Automatic accepts that kept the original topic: 77 rows. These carry residual label error. The 92 percent audit precision does not say which ones.
- Automatic accepts after an unaudited rewrite: 25 rows. Same residual error, and the topic text is the rewrite.

Keep all three groups in the candidate set and report the noise flag in the training manifest. Do not drop the automatic rows only because an estimated minority may be wrong. Do not regenerate labels to look for that minority.

Exclude the 17 known-invalid documents and the 47 rejected or uncertain documents. The named exclusions already cover the audited event listing, job advertisement, quotation plus session link, instruction-copying topic, link pointer, third-party quotation, clip pointer, and punch-line-copying topic. Also exclude job advertisements, events, link pointers, promotions, and third-party-only quotations if any later join touches a class the inventory already rejected.

A neutral topic is valid when the author-written response addresses it. The topic does not need to contain the author's conclusion. The response text stays the authentic post. No synthetic target is added.

## Run shape, if it is separately authorized

One new experiment directory. One fresh topic-to-document adapter. Do not resume checkpoint 250, and do not add either raw-text LoRA to it.

Train on admitted train-owned blog topic-document pairs plus these 205 social pairs. Keep the existing blog targets unchanged. One planned pass, with the social rows kept from dominating the optimizer by the same kind of visit cap used here if their count would otherwise exceed the blog visits. Freeze that cap before the first step. Score with the unchanged `october-2026.v1` evaluator, retrieval off, against checkpoint 250 and the unmodified instruct model. Reuse matched generations where the prompt, seed, budget, and adapter identity match.

Select a replacement only after that comparison. A style gain with a loss of task adherence, format compliance, or copy control would leave checkpoint 250 in place.

## What this design leaves unresolved

The automatic labels still contain unknown errors. A poor topic can train the model to answer a subject the post does not address. The manifest should count disclosed-noise rows, and the write-up should treat a failure on the full 205 as a result about that noisy mixture. It would not, by itself, show that the audited subset would fail.
