# Application backend integration

The demonstration has two generation paths. They are selected by name. The application was not deployed.

## Paths

| Backend label | Code | What it loads |
|---|---|---|
| Checkpoint 250 QLoRA | `host_finetune.demo_backend.run_checkpoint` | The QLoRA adapter at `checkpoint-250`, hash `11af8df6…b4e6ed`, through `checkpoint250_pipeline.generate` |
| Ollama legacy | `generate.run_rag_pipeline` | Whatever Ollama tag the caller names, including `llama3.1` and `lemkin-relabel` |

`generate.py` is still the Ollama implementation. The new dispatcher does not rename that tag to checkpoint 250. A unit test calls the Ollama path with `gen_model="lemkin-relabel"` and checks `is_checkpoint_250` is false.

## Where the choice lives

`user_interface.py` puts “Generation backend” first in the sidebar. The default is Checkpoint 250 QLoRA. The token-budget control defaults to October (blog 768). Production (blog 2,008) is the other choice. Persona and format-specification boxes default off. Retrieval stays off in the demonstration; the caption says so. Dense retrieval and LightRAG are not checkboxes.

On success the page shows the full draft, a caption taken from the result flag rather than from the menu alone, and the recorded metadata: backend, checkpoint flag, Ollama model when that path was used, adapter hash, base snapshot, budget, token cap, prompt tokens, stop reason, validation labels, retrieval, seed, and the instruction. `LemkinError` and `DemoError` are shown as “Generation failed,” with the hint when one exists.

`backend/main.py` accepts `backend` (`checkpoint250` or `ollama`), `budget`, and `seed`. The default backend is `checkpoint250` and the default budget is `october`. The response carries the draft plus the same identity fields. Ollama still requires audience and goal. A missing checkpoint snapshot becomes an HTTP 502 whose detail is the pipeline error.

Audience and goal stay on the Ollama prompt only. The checkpoint path receives format, topic, budget, seed, and the two optional blocks.

## Checks that ran without the GPU

`.venv-test` ran `tests/test_checkpoint250_pipeline.py` and `tests/test_demo_backend.py`: 14 passed, and the Streamlit file was skipped because that environment has no `streamlit` install. The checkpoint test checks the hash, rejects a missing snapshot with the on-disk error, rejects `youtube_script`, and checks that a loader error is not replaced with an Ollama draft. The production smoke then called the same adapter loader the demonstration calls.
