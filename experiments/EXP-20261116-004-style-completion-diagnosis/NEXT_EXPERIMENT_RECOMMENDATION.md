# Next step

Keep checkpoint 250. Do not train another adapter on this evidence.

The style gap is a LinkedIn full-text distance on shorter EOS posts. The first 100 words of long LinkedIn pairs barely move, and the fixed-length interval includes zero. The completion gain is mostly those same LinkedIn posts, plus talk, reaching EOS on a sentence instead of dying at the token ceiling. Blog completion did not change. A development pilot on checkpoint 250 found that adding "end on a complete sentence" produced hashtag endings and a worse sentence-final rate, and that a 200-token LinkedIn ceiling increased mid-sentence cuts and style distance.

The single next check, if one is authorized later, is inference-only and still on development questions: generate with checkpoint 250 under the unchanged one-line prompt and the existing ceilings, then cut each draft back to its last sentence boundary. Score that trimmed text with the existing style distance, the existing completion gate, length, and, only if the trace matches the frozen schema, task adherence. Do not retune the prompt from the result. Do not run it on the October panel until that development check shows the trim does not open a style gap.

Do not add the complete-sentence line. Do not lower the LinkedIn ceiling. Do not run another full fine-tune to chase epochs or more social rows. LinkedIn exposure was already about 76,000 supervised tokens with specific topics in the checkpoint 250 plan.

## Memory behavior retained

`EXP-20261116-003` `config/train.py` still releases unused CUDA cache only at an optimizer-step boundary, and only when dedicated free memory is under 2 GiB with at least 1 GiB reclaimable, or under the 1 GiB floor. Eighteen releases returned about 7.0 GiB of reserved memory and about 7.6 GiB of dedicated free memory, in about 0.04 seconds, without changing the live allocation. Dedicated free read zero before cleanup at steps 51 and 143 and recovered on that boundary. `expandable_segments` stayed on. No hardware setting was changed for this diagnosis, and no second training run was started.
