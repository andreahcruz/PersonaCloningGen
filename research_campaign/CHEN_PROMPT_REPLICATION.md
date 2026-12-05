# Chen prompt replication

Paper: Chen and Moscholios, “Using Prompts to Guide Large Language Models in Imitating a Real Person’s Language Style,” arXiv:2410.03848v1, 4 October 2024. Local file `docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf`, 10 pages.

## The three Task-2 conditions, from the prose

Task 2 asks Llama 3 to continue a supplied conversation as a dialogue between two new roles, A and B, in the language style of a target role, for 10 paragraphs. Dataset 3 is interview text. The target role in the paper is the renamed speaker Mark2. All three conditions are applied to that continuation task.

1. Standard prompt. A zero-shot prompt with the same four elements as the Task-1 prompt. The paper says those elements are defined in Table III and the full string is Table IV and Figure 1. The implementation places a training-text segment into a part of the prompt called “Given Text.”
2. Chain-of-thought prompt. The same four elements, except the instruction element. That element adds a plan that tells the model to follow three steps. Figure 1 is also cited for this string.
3. Tree-of-thoughts. Two stages and four prompts, not one string. A plan prompt asks for three plans. A vote prompt selects the best plan, five votes. A conversation prompt asks for three conversations from the winning plan. A second vote prompt selects the conversation whose style is closest to the target. Figure 2 is the process diagram. The prompt strings are attributed to the appendix.

The paper’s own use is conversational imitation from interview paragraphs, with a 4,400-word sliding window. It is not a single-author blog written from a title. A faithful adaptation would keep the four-element structure and the three-step plan, substitute Lemkin train text for the interview window, and ask for a blog rather than a ten-paragraph A/B dialogue. That substitution is only valid once the original strings are in hand.

## Why no drafts were generated

The four-element strings are not in the extracted PDF text. PyMuPDF reports no images and no drawings on any of the 10 pages, so Figure 1 and Tables III and IV are not recoverable as graphics either. The arXiv HTML and the arXiv source tarball (`PaperForReview.tex`, 42,255 bytes) cite Figure 1, Table IV, and an appendix, and they do not contain those objects. A byte search of the PDF for “You are” and “Given Text” fails because the text is compressed; the decompressed text layer also lacks the prompt wording.

No compact-persona prompt already in this repository was treated as equivalent. No generation was run. The checkpoint-250 one-line prompt was not compared with invented stand-ins.

## Fidelity

| Field | Value |
|---|---|
| Core mechanism implemented | No. The three strings were not recovered. |
| Exact original-paper reproduction | No. |
| Adapted experiment | Not run. |
| Experimental result | None. |
| Confirmation | Not started. |

The block is the missing figure, table, and appendix text in the deposited arXiv v1 files.
