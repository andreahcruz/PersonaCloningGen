# Resume validation

The pass-2 adapter was rehashed and matches `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. The frozen pairs were rehashed and match `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. Both files stay in `experiments/EXP-20261128-001-dpo-cp250-multitask/` and are not rewritten.

The step-8,000 optimizer file is present and is 335,922,723 bytes. The completed run used AdamW with a constant learning rate of 5e-7 and no scheduler, so there is no scheduler state to restore. The completed run did not save RNG state. Dropout is 0 and the training step does not sample. The continuation loaded those saved Adam moments. The restored parameter-group learning rate is 5e-7.

The reference cache from the completed run is reused. Its recorded init gap on the first eight chosen sequences was 0. Gradient checkpointing stays on. Disabling it changed short-task gradients by about 1.4 percent relative L2, so that change was not adopted. The historical 1e-3 and 0.01 equivalence failures remain failed.

Pass orders for passes 3, 4, and 5 are stored in the new experiment and were shuffled with seeds 2,984,002, 2,984,003, and 2,984,004. This run executes only pass 3, steps 8,001 through 12,000.
