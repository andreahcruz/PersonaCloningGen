# Handoff

FINAL-01 is the readiness pass. Checkpoint 250 stays. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training, no evaluator edit, no test generation.

Read these files in this directory before changing the demo:

- `APPLICATION_ACCEPTANCE_TEST.md` — Streamlit script generated a 2,094-character October blog. The graphical browser did not.
- `API_ACCEPTANCE_TEST.md` — local `POST /generate` returned that hash at 768 and, only when asked, at 2008. Ollama failed closed on a missing `lemkin_content` collection.
- `FINAL_EVALUATION_PROTOCOL.md` — the test file is unused. Its stored cap is 2008. `generate_suite.py` cannot take a base-model arm.
- `RESEARCH_RESULTS_MASTER_SUMMARY.md` — later methods did not clear the 0.05 rule. That is not a claim of global optimality.
- `REMAINING_WORK.md` — a human click-through, the Ollama collection decision, the authorized test, and the course slides.

Do not install Streamlit or FastAPI into `host_finetune/.venv`. The external target is `C:\Users\okevi\AppData\Local\sjsu-298b-streamlit`, with its NumPy 2.4.6 files moved aside.
