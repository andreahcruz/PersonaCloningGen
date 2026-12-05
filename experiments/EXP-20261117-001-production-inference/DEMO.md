# Demo

Use the project virtualenv that has PyTorch and Unsloth. The repository `venv` does not. The GPU needs the 4-bit Llama 3.1 8B checkpoint 250 adapter. Retrieval is off. Each invocation loads the adapter, writes one JSON line, and prints the returned text plus stop metadata.

```text
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261117-001-production-inference\config\infer.py --topic "How should founders think about ownership by the time of an exit?" --format blog --preset production --seed 250
```

Formats are `blog`, `linkedin`, and `x`. Presets are `production`, `october`, and `corpus_p90`. Add `--context "..."` only when the caller wants that text appended. Add `--no-cleanup` to return the raw generation. The log always keeps `original_answer`.

The log is `experiments/EXP-20261117-001-production-inference/raw/inference_log.jsonl`.

Recompute the recorded checks, without generating again:

```text
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261117-001-production-inference\config\test_trim.py
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261117-001-production-inference\config\score_trim.py
host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261117-001-production-inference\config\score_budget.py
```

`score_trim.py` only reads EXP-20261116-004. `score_budget.py` only reads this experiment's `raw/budget_pilot.jsonl`. Neither script calls the October evaluator.
