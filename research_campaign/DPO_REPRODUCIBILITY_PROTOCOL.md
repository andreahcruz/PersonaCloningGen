# DPO reproducibility protocol

Written before the two new training runs and before any new development generation. Checkpoint 250 stays selected. No adapter is promoted from this phase.

## Preserved evidence

- Checkpoint 250 safetensors SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` is not modified.
- Original 12-pair DPO directory SHA-256 `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` is not modified.
- `EXP-20261126-001-dpo-confirmation` stays as recorded. Its 24 confirmation topics are consumed. The 32-topic test stays consumed. Neither is read for training, preference construction, checkpoint selection, or scoring in this phase.

The confirmation report stands: full-article style favored the original DPO adapter on development (−0.067 [−0.121, −0.023]) and confirmation (−0.092 [−0.137, −0.050]). First-200-word style and perspective were unresolved on confirmation. Those six primary intervals had no multiplicity adjustment.

## Recovered configuration

Source: `experiments/EXP-20261124-001-authentic-dpo`. The training objective is the 12 base-rejection triples in `raw/pairs_base.jsonl`, in file order:

`blog:3`, `blog:236`, `blog:460`, `blog:679`, `blog:929`, `blog:1198`, `blog:1565`, `blog:1842`, `blog:2189`, `blog:2527`, `blog:2850`, `blog:3146`.

The checkpoint-250 rejection file is not the training objective.

| Setting | Recovered value |
| --- | --- |
| Initial policy | A fresh load of checkpoint 250 |
| Frozen reference | The same checkpoint 250. Completion log probabilities are recomputed and compared with the archived cache |
| LoRA | r 16, alpha 32, dropout 0, bias none, targets q/k/v/o and gate/up/down |
| Optimizer | AdamW with only the learning rate set, so the library default weight decay 0.01 applies |
| Effective batch | 1 pair per optimizer step |
| Gradient accumulation | None. One backward, then one step |
| Learning-rate schedule | Constant 5e-6. The original script created no scheduler |
| Warmup | None |
| Beta | 0.1 |
| Maximum length | 896 tokens for prompt plus completion |
| Truncation | The prompt is kept. The completion is cut so the sum fits |
| Prompt masking | Completion tokens only |
| Step budget | 24. Pair `i` is used at steps `i` and `i+12` |
| Gradient clip | 1.0, as in the original loop |
| Original manifest seed | 298 is recorded on the manifest. The original training loop does not call a manual seed |

The archived reference cache matched the policy at step 0 with difference 0. The last logged DPO loss was about 0. This phase does not treat that loss as a reason to stop early or to pick a checkpoint.

## Seeds, predeclared

The only intended change is the training seed, set with `torch.manual_seed` and `torch.cuda.manual_seed_all` immediately before each policy is loaded.

- Repeat A: seed 299.
- Repeat B: seed 301.

What that seed can affect: the PyTorch RNG and the CUDA RNG.

What it does not affect in this configuration: pair order, the preference texts, beta, the constant learning rate, truncation, prompt masking, LoRA dropout (it is 0), or initialization (the weights are loaded from checkpoint 250, not drawn). No completion is sampled during training. If the two step-24 adapters match, these are not independent stochastic replications. The runs still record that result.

## Checkpoints

After optimizer steps 6, 12, 18, and 24, each run saves the adapter, the optimizer state, and the RNG state. Those four files are states of one 24-step trajectory. They are not four separately tuned short runs. The constant learning rate is unchanged at every step.

## Development evaluation

The exploratory panel is the 24 `development` / `p0` rows. Arms at step 24: checkpoint 250, the original DPO adapter, seed 299, and seed 301. Existing generations are reused only when the adapter identity, stored instruction, topic seed, and decoding match the frozen contract: temperature 0.7, top-p 0.9, repetition penalty 1.15, 2008 new tokens, retrieval off, persona off, format off.

Paired intervals use `summarize_paired`, seed 298. They describe title-to-title variation. The two new seeds are a limited check, not a variance estimate.

## Trajectory subset, frozen before generation

The first four conventional and first four Dear SaaStr development rows, in file order:

`development:00`, `development:01`, `development:02`, `development:03`, `development:04`, `development:05`, `development:06`, `development:07`.

Source ids: `blog:1000`, `blog:1011`, `blog:1015`, `blog:1021`, `blog:1030`, `blog:1037`, `blog:1039`, `blog:1047`.

Steps 6, 12, 18, and 24 from both new runs are scored on this subset, with checkpoint 250 and the original DPO adapter as controls. The comparison is exploratory. It does not select a checkpoint.

## Stop

No new preference set, beta sweep, learning-rate sweep, or content-matched DPO run is launched from this protocol.
