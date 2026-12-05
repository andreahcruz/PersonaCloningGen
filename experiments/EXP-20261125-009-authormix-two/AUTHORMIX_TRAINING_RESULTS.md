# AuthorMix training

`EXP-20261125-009-authormix-two` is a two-author adaptation. It is not the paper's ten Gutenberg authors, and it does not use the Toward-and-MIS reward. The mixing loss is token likelihood of eight train-only Lemkin sentences. The published reward needs the Babakov mutual-implication model, which is not local.

The forward pass applies the paper's effective update. For layer `j` and module `m`, the added activation is the sum over authors of `M[i, j] * scale * x A[i] B[i]`. The factors are not averaged before multiplication. Scale is `16/8`. LoRA rank is 8 and alpha is 16, on every Llama attention and MLP projection. The base is the pinned Llama 3.1 8B Instruct 4-bit snapshot. Checkpoint 250 was not loaded.

Each source adapter trained for 12 steps on eight PEGASUS paraphrase pairs. Twain is `a637c77d037495d620059596f4e6c09ac49e004018be3658efba2415b6253408`. Austen is `b343ef1583147c450b5e9a5a270cd5f0662b1640b9484940a1faac14b81bae34`. The direct Lemkin control is `8d258458e16a2dfd22c737fe0b2462d6ae50ace77c046a851dd746d1c3296b32`.

The mixing gradient at the first step was 0.884. The learned coefficients moved from 0.5 into the range 0.442 to 0.672. None of the 64 learned values is negative. A separate probe with a coefficient of −1 did change the logits, so the implementation accepts negative weights. Setting only layer 0 moved that layer and left layer 5 at zero. Reloading the saved coefficients reproduced the logits with max absolute difference 0.

A ten-author run would repeat the source-adapter stage about five times. That stage fit this machine, and it was not executed.
