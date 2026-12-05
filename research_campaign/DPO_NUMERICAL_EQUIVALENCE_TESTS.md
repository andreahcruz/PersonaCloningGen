# Numerical comparison

Tolerances were fixed before the run: sequence log probabilities within 5e-3, DPO loss within 1e-4, and every trainable LoRA gradient element within 1e-3 absolute. Those are the pass lines. They were not widened after the results.

Both paths saw the same checkpoint 250 model. The cases were a complete short pair (`blog:3`, 509 and 575 tokens, end-of-turn supervised) and a truncated unequal pair (`blog:236` cut at 896, rejected 788, end-of-turn dropped). Prompt tokens were masked. At initialization the margin is zero and the loss is 0.6931471824645996.

| Case | Chosen log-prob gap | Rejected log-prob gap | Loss gap | Max gradient element gap | Largest eager element |
| --- | ---: | ---: | ---: | ---: | ---: |
| Truncated 896 | 1.2e-4 | 0 | 6.1e-6 | 0.039 | 17.2 |
| Complete short pair | 6.1e-5 | 0 | 3.0e-6 | 0.020 | 4.86 |

Log probabilities and the scalar loss pass. The absolute gradient line does not. The largest miss is 0.039 on an element whose eager value is 17.2, about 0.2 percent of that element. Gradient norms differ by about 0.1 percent (163.18 versus 163.36 on the truncated pair). All 448 trainable tensors received a gradient. A float32 cosine of the flattened gradients exceeded 1 because the dot product and the norms were accumulated in float32. That cosine is not usable, and it is not reported as agreement.

One discarded AdamW step at 5e-6 moved a weight by 5.0e-6 and left a nonzero margin of 4.57. After that step the largest gradient-element gap was 0.0013, still just outside 1e-3. Adding the two pairs' gradients produced a max gap of 0.069, in line with the sum of the per-pair gaps rather than a change in loss scale. The zero-margin loss stayed at log(2), so the beta of 0.1 is still applied to a summed log probability and not to a token average.

The scalar objective matches closely enough that the existing 896-token adapters remain valid short-context controls. The gradient tensors are not elementwise identical at the predeclared absolute tolerance.
