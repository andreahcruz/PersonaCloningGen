# Pair generation protocol

This protocol was fixed before any paraphrase was generated.

The sample is the sorted train-sequence ids at indexes 50, 250, 450, 650, 850, 1050, 1250, and 1450. Those indexes are not the EDITORS audit indexes. The bodies come from the train split already used by `EXP-20261116-001`. Validation bodies, confirmation bodies, and the 32-topic test are not read.

Each unit is the first 60 tokens under the PEGASUS tokenizer, matching the paper’s comment-length cap. The paraphraser is `tuner007/pegasus_paraphrase`, with the paper’s nucleus sample: top-p 0.80, temperature 1.5, beam size 8, and at most 60 new tokens. The audit seed is 298 so the sample can be repeated. The paper does not name a seed.

A pair is a source span and one PEGASUS paraphrase. It is not an EDITORS neutral statement and not an 8B rewrite. The target side of a later reconstruction pair would be the original span, conditioned on a STYLE embedding of train-only Lemkin text. That reconstruction file is not built unless the audit passes.
