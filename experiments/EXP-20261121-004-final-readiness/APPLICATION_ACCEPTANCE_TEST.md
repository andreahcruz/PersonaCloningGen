# Application acceptance test

The page is `user_interface.py`, title “Lemkin-style Generator.” The training environment is `host_finetune/.venv` (Python 3.11.9). Streamlit is not installed there. Installing Streamlit 1.29 into that environment would pin NumPy below 2 and replace the working NumPy 2.3.5, so it was not installed there.

Streamlit 1.67.0 was installed with `pip install --target` into `C:\Users\okevi\AppData\Local\sjsu-298b-streamlit`, outside the repository. That install also brought NumPy 2.4.6. Unsloth refuses to run when the loaded NumPy (2.3.5 from the training environment) disagrees with a visible 2.4.6 distribution, so the target’s NumPy package, `numpy.libs`, and `numpy-2.4.6.dist-info` were moved to `C:\Users\okevi\AppData\Local\sjsu-298b-streamlit-numpy-aside`. After that, the training interpreter imports Unsloth with NumPy 2.3.5.

Launch that was used:

```text
$env:PYTHONPATH = "c:\Users\okevi\SJSU\DATA298\298P;C:\Users\okevi\AppData\Local\sjsu-298b-streamlit"
host_finetune\.venv\Scripts\python.exe -m streamlit run user_interface.py --server.headless true --server.port 8501 --browser.gatherUsageStats false --global.developmentMode false
```

`--global.developmentMode false` is required. Streamlit 1.67 rejects `--server.port` while development mode is on.

A fresh session’s format list now starts with `blog_draft`. That is a one-line order change in `user_interface.py` so a new session matches the research default. Persona and format-spec checkboxes remain default off in code. Retrieval stays off. YouTube script is still rejected by the checkpoint backend before the model loads.

## Graphical browser

The page at `http://127.0.0.1:8501` was opened with the IDE browser.

Observed:

- Title “Lemkin-style Generator.”
- Generation backend “Checkpoint 250 QLoRA.”
- Format `blog_draft`.
- Token budget “October evaluation (blog 768).”
- Caption that Ollama, including `lemkin-relabel`, is not checkpoint 250.
- Caption that retrieval stays off.

Not completed in the browser:

- Entering a topic and generating a blog. Automated fill and typing updated the accessibility value, and the Streamlit session still showed “Please enter a topic.”
- Switching October and production budgets.
- Switching to Ollama and generating.
- Selecting a missing model.
- Selecting `youtube_script`. That browser action was not performed. The rejection is covered by the existing `DemoError` unit test and by the API call in `API_ACCEPTANCE_TEST.md`.

One real browser failure was displayed: “Unexpected error: numpy was upgraded mid-session…” while the 2.4.6 distribution was still on `PYTHONPATH`. The page showed that error. It did not substitute the Ollama backend. The NumPy files were moved aside after that failure. The browser was not used again for a successful generation.

Do not describe the browser session as a successful blog generation.

## Streamlit testing API

`config/streamlit_apptest.py` drives `user_interface.py` through `streamlit.testing.v1.AppTest`. Widget values are set inside the Streamlit runtime. This is the application script, not a click in the graphical browser.

Command, from the repository root, with the same `PYTHONPATH` as the server:

```text
host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261121-004-final-readiness/config/streamlit_apptest.py
```

Result in `raw/streamlit_apptest.json`:

| Field | Value |
|---|---|
| Backend | Checkpoint 250 QLoRA |
| Format | blog_draft |
| Budget | october |
| Topic | A renewal clause belongs in the first enterprise contract |
| Errors | none |
| Success | Done! |
| Markdown length | 2,094 characters |
| Caption | Backend: checkpoint 250. This label is taken from the backend result, not from the menu alone. |

The saved `exception` string `ElementList()` is how an empty AppTest exception list stringifies. `errors` is empty, and the run exited 0 in about 127 seconds. The article ends “(An updated SaaStr Classic answer).” The log warned that both `max_new_tokens` 768 and `max_length` 825 were set, and `max_new_tokens` takes precedence. That warning is existing behavior. It was not changed.

Status: the Streamlit script can generate a complete October checkpoint-250 blog. A person clicking through the graphical page was not shown to do so in this session.
