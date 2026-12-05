# Curriculum quality and exposure

The training file has 6,266 rows. Persona writing is 3,966 of them: 1,573 complete articles, 800 openings, 593 continuations, and 1,000 short posts, about 2.03 million target words. Topic conditioning adds 356 short posts, about 35,000 words, using a unique closed-vocabulary keyword. Realization adds 1,387 dollar-figure rows after the percent-only filter. Synthetic capability rows are 216 and about 2,000 words.

A 40-step run with four examples per step sees 160 examples. The loader round-robins kinds, so those 160 visits are about 23 from each of the seven kinds. The 24-row kinds are not repeated after they run out. An 80-step run then spends the extra visits on persona, realization, topic, and counterfactual rows. Loss is the mean of the four per-example token means, so a short capability row has the same example weight as a blog and a much smaller share of the tokens in the forward pass.

The builder kept posts that fit in 4,096 tokens and dropped 27 articles and 7 continuations. Training then uses 3,072, which keeps 1,511 articles, 576 continuations, every opening, and every short post. Supervised tokens at that limit are 2,540,727 for persona and 1,422,149 for dollar realization. The end-of-turn token 128009 is appended and included in the loss. Prompt tokens are masked. Nothing that is kept has been truncated.

What this mixture can teach is persona writing, a closed topic label, copying figures that were taken from the target post, and a short templated counterfactual. What it does not contain is an independent retrieval passage, a LightRAG proposition, or a broad instruction-following corpus. Those gaps are recorded before training. The run is a test of the mixture that exists, not a claim that every requested capability has a large training set.

Duplicate-family isolation follows the train split. Development and confirmation group ids from the frozen topic file are removed. The same post can appear as a persona row and a realization row. That is the same document used for two tasks, not a second document family.
