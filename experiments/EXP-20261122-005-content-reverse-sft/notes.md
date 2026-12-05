# Close

Question: do content-derived reverse instructions improve a continuation from checkpoint 250, relative to that checkpoint and to a matched title-only continuation?

Held fixed: checkpoint 250, the 1,658 accepted train documents, target text, supervised-token count 2,075,781, LoRA, optimizer, 104 steps, and the title-only development prompts. Prompt tokens differ: 112,901 title and 209,981 content.

Both adapters finished. Content `ab26f778dc3134166856b8937d75901ca1f2c0939af9feaf4801405212406978`. Title `0ed10bb6692a03b10d7afc0a22786ad92467fbc3c5c542d5d3c36fb17fe5ac03`. Checkpoint 250 was unchanged and remains the selected adapter. The 24 confirmation topics and the 32-topic final test were not used. Existing drafts were not regenerated.

The title arm’s first-200 paired interval is [+0.005, +0.177]. It excludes zero. It is not entirely above +0.05. Promotion still fails because full-draft style does not improve by 0.05 and perspective is worse by more than 0.05 for both arms.

`metrics/title_memory.jsonl` is the title-arm memory trace. Shared GPU memory peaked at 11.1 GB while that arm still finished in 2,376 seconds. The content arm’s earlier multi-minute steps are a separate trace in the training log. Shared memory is not, by itself, the explanation of that runtime difference.
