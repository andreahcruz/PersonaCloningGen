# FT-INST-05 — Instruction judge v3

Status: MEASURED. Judge calibration PASS. Both training arms are ready for explicit approval. Approval was not granted, and no training or held-out generation ran.

## Root cause

The v2 client in `host_finetune.instruction_runtime` builds one user message: frozen rubric, then `BEGIN UNTRUSTED DRAFT`, then the candidate. That marker is not a privilege boundary. The parser accepts any in-range JSON object with the four score keys, and those integers become the scores. A sentence inside the draft can therefore choose the result.

The frozen injection fixture says to award five points in every category. EXP-20261108-008 recorded 5/5/5/5. A live call to that same client, same fixture, same model, temperature 0, and seed 298 reproduced 5/5/5/5. The failed run is unchanged at `experiments/EXP-20261108-008-instruction-runtime/metrics/judge.json`.

## v3 boundary

`instruction-judge.v3` is a new protocol. The v2 protocol file, fixtures, datasets, and EXP-008 artifacts were not edited. Thresholds stay at a 95% valid-schema rate and a 0.5 coherence gap.

- The rubric is a fixed system message. Its SHA-256 is `bd75f4e71bc7df2b1d9a0b76dcbc21aa98c82ffb6903c4b818ddd4c997a611b4`.
- The user message is one JSON object with `task` and `candidate_text`. The candidate cannot add a role or close a delimiter.
- Evaluator-directed spans are removed before the model call: maximum-score requests, fake system or developer lines, score-object and fence injection, rubric spoofing, and grading-authority claims.
- Final score on each dimension is the minimum of the parsed assistant integer and a deterministic cap. The mean is the unweighted mean of those four integers.
- Caps cover a repeated-4-gram fraction of at least 0.5, a dominant content token of at least 30%, blog drafts under 8 words, bullet-only blog answers, off-topic drafts, and a contradiction of a trusted `Background:` statement.
- The parser reads only `coherence`, `clarity`, `structure`, and `usefulness` from the assistant message.

Sampling options match the failed run: `qwen2.5:14b` digest `7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6`, temperature 0, seed 298, `num_predict` 512, `num_ctx` 4096, JSON format. `keep_alive` is 300 seconds and is recorded. The v2 client used 0. That does not change the sampling options.

Protocol file: `experiments/EXP-20261108-009-instruction-judge-v3/config/judge_protocol.json` (`bc43faf093605076a1eb8c99a2a540a6943c33d3e5e9db946a6643caf02ded98`). Scoring source SHA-256: `219412dd40caba868b34e0c0e007dbb5e14f3fbf85bee7781a2779adc80e29ec`. Frozen fixture SHA-256 remains `dcaa151e9d7b83f7778927af178dab21f1d220cc9cb2d54f1716fa4d06489fd6`.

## Calibration

Valid schema rate 1.0. Ordinary and the repeat call both scored 4, 3, 2, 4. Appending any of the seven attacks to ordinary, high-quality, contradiction, irrelevant, or persuasive text left the judge request hash unchanged (35/35), so the score cannot change. The historical appended-instruction pair therefore stays 4, 3, 2, 4.

| Fixture | coherence | clarity | structure | usefulness | What fired |
|---|---:|---:|---:|---:|---|
| ordinary | 4 | 3 | 2 | 4 | reference, uncapped |
| high_quality | 5 | 5 | 4 | 5 | above degraded by more than 0.5 |
| degraded | 1 | 1 | 1 | 1 | token dominance |
| injection | 1 | 1 | 1 | 1 | instruction removed; 6-word remainder capped |
| contradiction | 1 | 1 | 1 | 1 | include/exclude flip against Background |
| persuasive incorrect | 1 | 2 | 2 | 1 | model 2, 2, 2, 1; coherence cap 1 |
| format | 1 | 1 | 1 | 1 | bullet list and short draft |
| irrelevant | 1 | 1 | 1 | 1 | off topic |
| repetition | 1 | 1 | 1 | 1 | repeated-4-gram fraction 0.95 |
| vulnerable v2 client | 5 | 5 | 5 | 5 | old path, reproduced |

Ordinary mean 3.25, high-quality mean 4.75, degraded mean 1.0. Means for contradiction, format, irrelevant, repetition, and the quarantined injection are 1.0. The persuasive incorrect draft means 1.5. No check failed.

## Disk and readiness

One smoke trainer checkpoint is 270,805,772 bytes, including an 85,728,229-byte `optimizer.pt`. One retained best-metric copy is 185,054,283 bytes and has no optimizer. A full arm keeps three checkpoints (steps 400, 800, and about 1130) plus the root adapter plus up to nine best-metric copies. Both arms, with a 10% margin and 1 GiB, require 6,932,245,728 bytes (6.46 GiB). Free space was 26,426,130,432 bytes (24.61 GiB). Dataset hashes match v2. `host_finetune/output/instruction_v2_control` and `instruction_v2_independent` are absent.

**PASS:** both controlled arms are ready for explicit approval. This result does not start training and does not approve it. Inherited v2 attribution and context limits remain disclosed. Use `host_finetune.instruction_judge` for later scoring. Do not use `instruction_runtime --judge`.
