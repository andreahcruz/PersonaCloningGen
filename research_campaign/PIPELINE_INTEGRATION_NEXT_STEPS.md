# Pipeline integration next steps

The bounded pilot is finished. Multitask DPO pass 2 stays the only active adapter. No context-conditioned fine-tuning was started.

## Use this context representation

Put supplementary context in a system message and leave the user message as the original title instruction. DEC-036 records that choice. Before-instruction placement also stopped the excerpt continuation, but it moved perspective farther. Sentence notes missed the topic-coverage floor. Do not go back to appending a raw excerpt after the instruction.

The standalone no-context call stays one user turn. The duplicate begin-of-text token and the template's date preamble were present in the closeout path and were not changed.

## What deserves a larger evaluation

Fine-tuning alone remains the style reference. On these eight titles every supplement increased full-article style distance.

LightRAG is the retrieval arm to carry forward if the next question is grounding. It raised topic coverage, had the higher number overlap, and did not produce an 8-word copy. It did not improve style or perspective.

The YAML format spec is the arm to carry forward only if the question is structure and topic coverage. It lengthened drafts and raised topic coverage, and it moved style the farthest of the single arms.

## What needs work before a larger run

Dense retrieval needs a leakage-and-copy check, not a top-k sweep. Perspective moved closer, topic coverage fell, and one draft shared 10 words with a passage.

The relationship block needs a shorter budget. It was dropped on five LightRAG prompts and seven combined prompts because the 2,048-token prompt ceiling would otherwise have been crossed.

Persona conditioning needs a perspective check before it is scaled. It produced the largest perspective movement and shorter drafts.

## Combined configuration

The stack interacts. It keeps LightRAG's topic and number-overlap range, loses dense retrieval's perspective result, inherits the format arm's length, and hits the 4,096-token output cap on four of eight titles. Do not treat the individual readings as additive. Do not open a full factorial search.

## Context-conditioned fine-tuning

There is a reason to keep the question open. The adapter completes an unfinished excerpt when that excerpt ends the user turn, and every added context in this pilot moved full-article style away from the fine-tuning-only baseline. System placement removes the continuation failure without new weights. It does not remove the style movement. That is not enough evidence to train. A larger comparison, still on development titles and still without the 376 reserved families, has to come first.
