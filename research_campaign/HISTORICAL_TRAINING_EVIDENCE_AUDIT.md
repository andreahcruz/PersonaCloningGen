# Historical training evidence

This audit is the record used to choose the supervised run. It does not copy DPO settings into SFT.

## Adapter being continued

Multitask DPO pass 2 is a LoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Rank 16, alpha 32, dropout 0, targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. The directory hash is `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. `inference_mode` is true in the saved config. A trainable load must set the adapter trainable and must not reinitialize the LoRA matrices. Pass 2 itself is not overwritten.

The DPO run that produced it used learning rate 5e-7, a 5,137-token pack ceiling, 4,000 pairs, and two passes. That rate was locked after earlier DPO runs at 5e-6 and one at 2e-6. It is a preference-learning rate. It is only a candidate for SFT.

## SFT rates already tried

| Rate | Where | Data and objective | What happened | Transfers to this SFT? |
|---|---|---|---|---|
| 1e-4 | EXP-20261003-005 relabel QLoRA, and the November blog and multitask SFT runs (EXP-20261117-005, EXP-20261118-001 and neighbors) | New or early LoRA, often sequence length 512, or later blog SFT at rank 16 | The early relabel adapter reached eval loss 1.3316. Later 1e-4 blog SFT built checkpoint 250's line. Mixed raw-text style transfer at a different setup moved style away from the author by about 0.37. | No. 1e-4 was for building an adapter, not for a short continuation of a finished DPO adapter. Using it here is an untested overwrite risk. |
| 1e-5 | EXP-20261119-002 retrieval-conditioned SFT, EXP-20261120-002, EXP-20261121-001 | Continuation-style SFT on checkpoint 250, AdamW 8-bit, weight decay 0.01, cosine, warmup 0.03, clip 0.3, 60 steps | The two retrieval arms did not show a context-use gain. Unsupported money strings were higher on one arm. Style movement was inside a wide interval. Checkpoint 250 stayed. | Partial. 1e-5 is the closest historical SFT continuation rate, on an earlier adapter and a different data mix. It did not teach note use in 60 steps. It is a screening candidate, not a default. |
| 5e-5 | EXP-20261125-006 SFT arm | A separate SFT probe | Not the pass-2 recipe. | No. Not used as a starting candidate. |
| 5e-6 and 2e-6 | Early DPO runs before the 5e-7 lock | Preference loss | 5e-7 was selected for DPO stability and the later multitask comparison. | The DPO outcome does not say which rate minimizes SFT regression. 2e-6 is inside the requested SFT screen. 5e-6 is the high end of that screen. |

## Other parameters

Gradient checkpointing with `use_reentrant` false was measured for training in EXP-20261110-009, including updates at long token lengths on this class of GPU. That evidence is about memory, and it transfers. The DPO trainer also enabled cuDNN attention and disabled the other SDPA kernels. Inference later kept the default math SDPA because cuDNN was slower and flash was unavailable. Training may use the checkpointed path that already completed updates. Inference comparisons stay on the closeout path.

Sequence length 512 was the early SFT window. Later document training used up to 16,384. This GPU's inference prefill at 6,144 tokens was not usable. Training memory is higher than inference, so 1,024 and 2,048 are the lengths to measure. 3,072 and 4,096 are not assumed.

Batch size 1 with accumulation was the memory pattern for DPO. Loss for SFT must mask the prompt and average over supervised tokens. The DPO packer truncates long answers. This run will drop examples that do not fit, instead of calling a truncated blog complete.

## Application failures being trained for

Checked against the raw rows, excluding the four `invalid_prompt_bug` confirmation generations. Topic-conditioned X posts reached the 256-token ceiling on both fresh titles under the length sentence (`confirm|x|development:10|length_instruction` and `development:13`). Supplied figures in `context|blog|northwind-hire|relevant_system` and `relevant_user` were not used. Those failures are real. They are not evidence that 1e-4 or 5e-7 is the right SFT rate.
