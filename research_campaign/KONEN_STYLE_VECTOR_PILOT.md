# Konen style-vector pilot

Experiment: `experiments/EXP-20261122-003-konen-steering/`. The official repository was read and not executed. The StyleVector direction from `EXP-20261120-003` was not loaded.

## What the paper and the code do

Konen et al., Findings of EACL 2024. Two constructions exist. Equation 4 averages trained per-sentence steering vectors. Equation 5 is the training-free construction used here:

`v_s = mean activation of class s − mean activation of the other classes`

at a layer. Equation 3 adds `lambda * v_s` to that layer’s activation. The official activation script stores the last token of each hidden state. The generation script wraps the MLP and adds the vector on every forward, including the prompt. Its live Shakespeare path uses layers 18, 19, and 20 together. A code setting named `mean` adds the class centroid itself. Equation 5 is the contrast, and that is the vector this pilot adds. Lambda 0 in their grid leaves the MLP output unchanged.

This is not Zhang’s StyleVector. StyleVector contrasts the last token of a prompt-plus-authentic-answer with the last token of a prompt-plus-neutral-answer, averages those paired differences, and adds the vector to the residual stream of generated tokens only.

## What this run changed

| Piece | This run |
|---|---|
| Model | Llama 3.1 8B Instruct, 4-bit, and checkpoint 250. Not Alpaca-7B. |
| Positive class | 64 admitted train-blog openings, families in the validation panel and the frozen test removed. |
| Negative class | 24 style-agnostic answers already stored in `EXP-20261120-003`. That file is the source list before the three 12-gram drops, so it is wider than the 21 retained StyleVector pairs. |
| Vector | Last-token output of decoder layers 18, 19, and 20, then Equation 5. The official script’s `hidden_states[18]` is one residual earlier than `layers[18]` under the Hugging Face index. This run uses the same module index for the recording and the addition. |
| Injection | Lambda 1.0 added to the MLP output before the residual, on cached decode only. Unsloth does not run the MLP module during decode, so a forward hook would not see those tokens. The prompt is not steered. |
| Control | The one-line prompt. Unsteered drafts are the seed-260 rows from `EXP-20261121-007`. |
| Decoding | Temperature 0.7, top_p 0.9, repetition penalty 1.15, maximum 2008. Not the paper’s short Alpaca completion. |
| Lambda grid | Only 1.0. The paper plots 0 through 4. |

Lambda 0 was checked before the pilot drafts. Eight greedy tokens with the patch and a zero coefficient matched eight greedy tokens with the original decode, on the base model and on checkpoint 250.

Vector norms were about 5.9, 6.4, and 6.9 on the base model and 6.5, 7.2, and 7.8 on checkpoint 250.

## Results

Difference is steered minus the copied unsteered draft. Twelve validation titles, seed 260, bootstrap seed 298. Lower style and perspective distances are closer to the October profile.

| Arm | Style | Perspective | Topic | Words | Stop |
|---|---|---|---|---|---|
| Base, unsteered | 1.989 | 0.752 | 0.917 | 452 | 12 EOS |
| Base, lambda 1 | 2.156 | 1.062 | 0.120 | 1,058 | 12 length stops at 2008 |
| Checkpoint 250, unsteered | 0.662 | 0.511 | 0.913 | 699 | 11 EOS, 1 length stop |
| Checkpoint 250, lambda 1 | 2.307 | 1.059 | 0.160 | 940 | 11 length stops, 1 EOS at 95 tokens |

| Contrast | Style | Perspective | Topic | Words |
|---|---|---|---|---|
| Base | +0.168 [−0.026, +0.345] | +0.310 [+0.063, +0.513] | −0.797 [−0.889, −0.702] | +606 [+556, +657] |
| Checkpoint 250 | +1.645 [+1.356, +2.071] | +0.548 [+0.488, +0.613] | −0.753 [−0.807, −0.681] | +241 [+13, +452] |

The first 200 and 400 words also moved away from the style profile, and those checkpoint intervals exclude zero. Sentence-final punctuation fell from 7 of 12 to 0 of 12 on the base model. The steered openings are not blogs. They break into token fragments and repeated characters within the first lines. Lambda 1.0 at these three layers is strong enough to leave the language the October metrics assume.

No arm was promoted. No confirmation topics were generated. A smaller coefficient is a new preregistered run, not a replacement for this one.

## Fidelity

| Field | Value |
|---|---|
| Core mechanism implemented | Yes. Equation 5, last-token means, added at the MLP output. |
| Exact original-paper reproduction | No. Different model, classes, decoder, and a single lambda. |
| Adapted experiment | Yes. |
| Experimental result | Yes. Lambda 1.0 collapses both models and moves October style and topic coverage the wrong way. |
| Confirmation | Not run. |
