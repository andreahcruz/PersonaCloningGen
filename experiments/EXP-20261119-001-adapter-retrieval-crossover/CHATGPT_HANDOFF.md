# ChatGPT handoff

1. Without retrieval, checkpoint 250 had the best mean October style on both sets (screening 0.692, confirmation 0.723). Seed 43 and blog-only step 215 were within a few hundredths, and every paired interval versus checkpoint 250 included zero and was wider than ±0.05. The base model was worse, and that screening interval excluded zero (style +1.14).

2. With the same frozen dense notes, no adapter was demonstrably closer than checkpoint 250. Blog 215 had the best dense mean on the 24-topic set (1.043 versus 1.169) and the interval was [−0.58, +0.32]. Every adapter’s own dense style and perspective were worse than its retrieval-off drafts, and those within-adapter intervals excluded zero.

3. With two frozen style excerpts, checkpoint 250 again had the best mean (0.743 versus 0.815 and 0.852). The excerpts did not improve style. They made perspective worse for checkpoint 250 and seed 43.

4. No previously rejected adapter overtook checkpoint 250. The 12-topic dense means that favored seed 43 and blog 215 did not become a paired difference that excludes zero on the 24-topic set. Seed 43 under the style excerpts was slightly worse than checkpoint 250, interval [+0.003, +0.229].

5. Dense retrieval spends authorial style and perspective. It does not buy a demonstrated drop in unsupported money or numbers. URL-bearing drafts become rarer. Long copying of the notes happens on 4 or 5 of 24 drafts per arm and is not the median draft. Most dense drafts still move away from the author profile with no 12-gram overlap.

6. The common invented specifics in this diagnostic are dollar amounts and percentages that are absent from the title and the notes. Unsupported URLs are less common. First-person event hits are sparse. Capitalized “names” are often headings. A saved checkpoint-250 draft did invent a role for Harry Stebbings; the money rules did not catch it.

7. The new lexical scorer does not change the earlier style ranking: checkpoint 250 with retrieval off stays ahead of retrieval-on, and ahead of the base model. It does change what 0.996 can be taken to mean. That figure is the LLM-judge rate `supported / (supported + unsupported + contradicted)` on 101 cells that returned claims in EXP-20261114-004, and it is blank when retrieval is off. These drafts still contain several unsupported money strings per article. Near-perfect claim support was not a lexical result.

8. The next training run should be 60 steps from checkpoint 250 on the existing 1,829 train-only blogs, with the same retrieved notes in both arms, and with 12-gram copies of those notes masked in the loss only in the treatment arm. Name masking is the wrong first intervention: quantities, not person names, dominate the flags, and retrieval itself is what moves the style. Do not start that run yet. Design is in `NEXT_FINE_TUNING_EXPERIMENT.md`.

9. The planned matrix finished: 96 screening generations, 144 confirmation generations with and without dense retrieval, and 72 style-excerpt generations. Three hundred twelve drafts, about 2.1 hours of GPU time. Step 429, LightRAG, and the final 16+16 test were not used.

10. Keep checkpoint 250, retrieval off, as the generation default. Keep the train-only dense index as a separate factual mode, not the default persona path. Do not promote seed 43 or step 215. The full architecture to test next is checkpoint 250 plus notes only after a training arm shows it can read those notes without the style and perspective penalty measured here.

## Files

`experiments/EXP-20261119-001-adapter-retrieval-crossover/`

Seed-43 weights were checked against manifest hash `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`, not the `9f9` transcription in the request. Nothing was deployed and no adapter was marked current.
