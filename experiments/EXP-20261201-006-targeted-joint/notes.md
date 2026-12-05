# Targeted joint SFT

Question: can one fresh LoRA, trained mostly on authentic medium-aware posts, use supplied figures inside a real post without collapsing to the short template that EXP-20261201-005 memorized?

Held fixed: pinned Llama 3.1 8B Instruct NF4 base, rank 16, alpha 32, dropout 0, seven target modules, pass-2 weights unread except for the directory hash, decoding 0.7 / 0.9 / 1.15, no Qwen judge, no reserved families.

Changed from EXP-20261201-005: token-mean loss, sequence 2048, capability rows kept to a few percent of visits, realization targets stay full posts, counterfactuals are edited posts rather than one shared sentence, and medium guidance is a separate optional block.

The budget, gates, and extension rule are in `config/budget.json`, written before training.

Outcome: 180 steps completed. Step 120 is closest on three plain blogs and still misses the fact gate. Step 180 puts both Pewter Foundry figures in one blog and invents additional facts. DEC-042 keeps pass 2. DPO and the architecture ablation were not run.
