# Notes

Question: can the checkpoint-250 application be exercised locally, and can the measured research be frozen into a final-test and demonstration plan without another training run?

Held fixed: adapter hash, October and production caps, evaluators, the frozen test file, the LightRAG snapshot, and the legacy Ollama code path.

Failures: the graphical browser did not commit a topic. `POST /generate` with the Ollama backend returned HTTP 502 because collection `lemkin_content` does not exist. FastAPI is not installed in the training environment; it was imported from an external target. Streamlit’s NumPy 2.4.6 files were moved out of that target after Unsloth refused a mid-session NumPy mismatch.
