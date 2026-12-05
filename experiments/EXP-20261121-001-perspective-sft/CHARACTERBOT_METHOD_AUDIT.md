# CharacterBot method audit

File: `docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf`. The filename’s “Li” is wrong. The PDF authors are Zixiao Wang, Duzhen Zhang, Ishita Agrawal, Shen Gao, Le Song, and Xiuying Chen. The paper title is “Beyond Profile: From Surface-Level Facts to Deep Persona Simulation in LLMs,” arXiv:2502.12988v3, 24 Jul 2025. The method name is CharacterBot.

## What the paper trains

Pre-training is next-token prediction on Lu Xun’s essays and on Authorial Perspective Reframing (APR). APR uses GPT-4o-mini to rewrite first person into third person with cues such as “Lu Xun discusses.” The paper’s example turns “Comparison is the best thing” into “Lu Xun discusses the importance of comparison.”

Fine-tuning then uses three GPT-4o datasets, about three items per essay:

- Multiple-choice questions grounded in one essay, four options, one correct answer, second person (“you”), no extrapolation.
- Generative questions that probe the author’s arguments. Answers must come only from the essay and keep the author’s wording.
- Style transfer: a neutral rewrite of a characteristic sentence, trained back into the author’s sentence.

CharLoRA is a second mechanism. Pre-training learns one low-rank pair, `B_pt A_pt`. Fine-tuning keeps `A_pt` shared and gives each task its own `B_i`. Only the active task’s `B_i` and the shared `A` train. Their rank is 64 on Qwen2.5-7B. This run does not implement that layout.

## What this run keeps

The isolated piece is generative perspective supervision. A question asks for the author’s view. The supervised answer is an exact passage from a train-owned article, not a paraphrase. Second-person wording follows the paper’s question frame. The question has to be answerable from that passage, including its conditions.

The control arm sees the same blog articles and a matched number of supervised tokens of other authentic author text. The treatment arm spends that auxiliary budget on the perspective questions. Rank, targets, learning rate, optimizer, seed, and step count stay on the existing checkpoint-250 QLoRA.

## What this run does not copy

- Third-person APR paraphrases. They need a paid model, and they replace the author’s first person with “the author argues.” Prior local review already marked that transformation as the wrong one for this writer. No APR text is trained.
- Multiple-choice items. A local model would have to invent three false options. Those options are not source quotations, so they are not in the training file.
- Style transfer. That task teaches surface wording. This run is about arguments and conditions.
- CharLoRA, a new rank, and a new base model.
- GPT-4o question writing. Questions are proposed by the local base Llama 3.1 8B and kept only when the answer span is verbatim.

The dataset remains provisional. Automated filters plus a Cursor-assisted read of at least 40 rows are not human approval.
