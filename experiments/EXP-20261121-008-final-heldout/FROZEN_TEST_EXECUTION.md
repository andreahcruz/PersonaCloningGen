# Frozen test execution

The test file was checked before generation. Its SHA-256 is `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5`. It has 32 rows, 16 Dear SaaStr and 16 conventional, 32 group ids, no overlap with the executed training visits, and no overlap with the frozen validation sample. `experiments/EXP-20261118-001-controlled-blog-sft/raw/test_generations.jsonl` was absent. Titles and bodies were not printed during the check.

The historical generator accepts only an adapter directory. A no-adapter load was checked on the instruction “a non-held-out smoke sentence,” seed 1, cap 24. The load had no LoRA config and stopped at the 24-token cap. That smoke file is `raw/smoke_base.json`. The test file was opened only after that check.

## Command

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261121-008-final-heldout/config/generate_heldout.py
```

Output: `experiments/EXP-20261121-008-final-heldout/FINAL_GENERATIONS.jsonl`.

Resume key: `(arm, prompt_id)`. One draft per arm per frozen row. No second candidate.

## Decoding

Temperature 0.7, top-p 0.9, repetition penalty 1.15, from `host_finetune/compare_adapters.py`. Maximum 2,008 new tokens, the value stored on each test row. Retrieval, persona, and format profiles are off. The October demonstration cap of 768 was not used.

## Script hashes at preflight

| File | SHA-256 |
|---|---|
| generate_suite.py | `509a6085b18fed97df8474f1234705fd356f77b19ebe972d158782702b9e09bb` |
| score_suite.py | `b6864419ec63eb9f45a4f4211b9a7ca00321ccee457e77706d96f063d47a8b05` |
| budget_pilot.py | `c08bc2f01f2452696156547f5ea23eefc2e8b4ac3e0b0bf9fc065065fac9f4c7` |
| voice_distance.py | `e5d163b15a7b433014a12a825e2062a7351cbea197c05ff75fbb5c888c313643` |
| voice_fixed.py | `15750177d087e87bfeaff0bb4bd0fbda8082c5c59349a5e1a7ec6656adacc3db` |
| bootstrap_ci.py | `b9e53dfbff3915f552ff535a51c5d1f0b34457cbd39f6ae1c1285417612bd61d` |
| panel.py | `34f4743ab3956272d0b74a52c046bd679f1e9eeda558efc0261db483e2c91f68` |
| compare_adapters.py | `670e7d448ad88dab65b5cc29504b11bd4d1efc0272ea5beccf4d2e085b686d64` |
| checkpoint250_pipeline.py | `fc3022adaaf6b73558c7ae0cefc19d90d95f37011fe0e797999f18bb08af9f5b` |

The held-out generator calls the same chat template, temperature, top-p, repetition penalty, and stop record as `budget_pilot.complete`. It also stores token ids. It does not write into `EXP-20261118-001`.

## Completion

The command exited 0 after 64 drafts: 32 base and 32 checkpoint 250. Every base draft stopped on an end-of-sequence token. Thirty-one checkpoint drafts stopped on an end-of-sequence token. `test_dear_saastr_07` stopped at the 2,008-token cap. No row was regenerated and no draft was discarded.

`experiments/EXP-20261118-001-controlled-blog-sft/raw/test_generations.jsonl` is still absent on purpose. The spent test record is `FINAL_GENERATIONS.jsonl` in this experiment. Do not run `generate_suite.py test` against these titles again.
