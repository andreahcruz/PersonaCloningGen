# Data quality

The authentic file has 1,916 rows and 391,316 supervised tokens, plus one end-of-turn token inside that count. Blogs are 29 percent of tokens after the cap, not a majority. Historical social posts are 28 percent. Topic rows are 13 percent of tokens and are repeated once in the visit order so they are closer to 30 percent of optimizer visits. Optional format rows are 6 percent.

Every kept target fits in 2,048 tokens with its prompt. The end-of-turn id supervised on the answer is 128009. Prompt tokens are masked out of the loss. No example is packed with another example, so attention does not cross a boundary.

The same social post can appear as a historical row, a topic row, and an optional-format row. That is repeated exposure of the target under different instructions. It is recorded, and it is limited to those three views. Blogs, openings, and continuations appear once.

Synthetic templates are not in this quality count. They are twelve rows in a separate file.
