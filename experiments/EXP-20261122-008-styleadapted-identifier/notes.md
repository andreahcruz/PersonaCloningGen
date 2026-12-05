# Style identifier

`EXP-20261116-001` already trained a next-token LoRA on the non-instruct Llama 3.1 8B and applied that delta to the pinned instruct model. That is the section 3.4 sum. It omitted the section 3.1 style identifier. This run adds only that identifier.

Training text, after the base beginning-of-text token:

```
Blog post written by [[Jason Lemkin]].
{article}
```

The article set, rank, alpha, learning rate, and step count match the no-prefix run. The identifier is not added at inference. Development prompts stay the frozen title lines. Checkpoint 250 is not loaded. Confirmation runs only if the development rule passes.

The run reached step 103 after a host-RAM stop at step 57 and a resume from `adapter/checkpoint-57`. Final adapter SHA-256 `6a26e68aad5382a73c6d94332f7a0441f0a08d2802e8d5846177c5252d195fcc`. Applying it to the pinned instruct model moved the last-token logits by 8.5. On the 24 development titles it moved full style +1.262 from checkpoint 250, interval [+1.127, +1.397]. The no-prefix control moved +1.314. Neither advances. See `DEVELOPMENT_RESULTS.md`.
