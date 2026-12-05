# API acceptance test

FastAPI is not installed in `host_finetune/.venv`. `fastapi==0.165.0` was installed with `pip install --target` and `--no-deps` into `C:\Users\okevi\AppData\Local\sjsu-298b-streamlit`. Starlette was already there from Streamlit. The training environment’s torch, NumPy, and Unsloth were not reinstalled.

Server:

```text
$env:PYTHONPATH = "c:\Users\okevi\SJSU\DATA298\298P;C:\Users\okevi\AppData\Local\sjsu-298b-streamlit"
host_finetune\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Uvicorn reported that it was running. Each call is a real `POST /generate` to `http://127.0.0.1:8000/generate`.

| Request | HTTP | Result |
|---|---:|---|
| Default body, `backend` omitted in the sense that the sent body sets `checkpoint250` and omits `budget` | 200 | `raw/api_blog.json`. `is_checkpoint_250` true. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. `ollama_model` null. `stop_reason` `eos`. `max_new_tokens` 768. Draft length 2,094 characters. Status `validated_october_one_line`. |
| Same route with `budget` `production` and seed 250 | 200 | `raw/api_production.json`. Same hash. `is_checkpoint_250` true. `stop_reason` `eos`. `max_new_tokens` 2008. Draft length 7,281 characters. Status list is `validated_october_one_line` and `production_budget_not_the_october_selector`. |
| `format` `youtube_script` | 502 | `raw/api_youtube.json`: “youtube_script is not a checkpoint-250 format.” No draft and no checkpoint label. |
| `backend` `ollama`, with audience and goal | 502 | `raw/api_ollama.json`: “Collection 'lemkin_content' does not exist.” The body is `detail` only. It is not labeled checkpoint 250, and the adapter was not substituted. |
| `backend` `missing-model` | 400 | `raw/api_bad_backend.json`: “backend must be checkpoint250 or ollama.” |

The omitted-budget case is the October default because `GenerateRequest.budget` defaults to `october` and the blog response used 768. Production length appeared only on the request that set `budget` to `production`.

The Ollama call did not produce text. The legacy path is still the path that ran, and it failed closed. A successful Ollama draft was not observed, so this test does not show a live Ollama article.
