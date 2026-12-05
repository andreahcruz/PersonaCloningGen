# Inference diagnostics

The historical generation path renders the chat template as text and tokenizes that string. Its prompt prefix is `128000, 128000, 128006`: a beginning-of-sequence token, then the same token again. Direct `apply_chat_template(..., tokenize=True)` starts `128000, 128006`. The two paths are different. The historical path stayed the control.

The installed repetition-penalty processor penalizes tokens in the prompt as well as tokens already generated, unless `prompt_ignore_length` is set. The campaign calls do not set it. A penalty of 1.15 therefore down-weights pieces of the supplied sentence.

Teacher-forced log probability of the continuation "Vesper Lane has $X million ARR." was higher for the supplied X than for the swapped X on both paths:

| Model | Path | Supplied | Correct minus wrong |
|---|---|---:|---:|
| Base | historical | 6.4 | 18.293 |
| Base | direct | 6.4 | 17.857 |
| Base | historical | 14.8 | 18.355 |
| Base | direct | 14.8 | 18.890 |
| Pass 2 | historical | 6.4 | 9.910 |
| Pass 2 | direct | 6.4 | 11.143 |
| Pass 2 | historical | 14.8 | 8.871 |
| Pass 2 | direct | 14.8 | 9.849 |

Pass 2 still prefers the supplied figure when that sentence is the continuation. The margin is about half the base model's. Free generation is a different result. At temperature 0.7 and penalty 1.15, the pass-2 blog did not state $6.4 million. Greedy decoding at penalty 1.0 did state $6.4 million and also said "$6m+". Greedy penalty 1.15 on the direct path still opened as a company profile and did not state 6.4 in the opening. Putting the three metrics in a system message, with greedy decoding and penalty 1.0, made pass 2 list all three and then invent "$1.5M in the bank."

One ordinary blog at penalty 1.0, same seed family, had style distance 1.321. The matched penalty-1.15 draft was 0.860. The lower penalty is not adopted. The duplicated BOS token is real and is not, by itself, the reason the blog omits the figure: the direct path omitted it too.
