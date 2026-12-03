# Demo with the trained models (Elon Musk SFT + Lemkin DPO pass 2)

The trained adapters are 8B models, too big for a laptop without a GPU. For the demo, a Colab GPU runs them and the
UI backend calls it through a public link.

| Persona | Model | Prompt (exactly as measured) |
|---|---|---|
| Elon Musk | Llama 3.1 8B + Musk SFT adapter (branch `vb-musk-dpo-data`, `musk_dpo/handoff/sft`) | `Answer this interview question in the style of Elon Musk: {question}` |
| Jason Lemkin | Llama 3.1 8B + Kevin's multitask DPO pass 2 (branch `handoff/dpo-pass2`) | `Write a {blog post / LinkedIn post / X post} in the style of Jason Lemkin about: {title}` |

## Steps (15 minutes before the demo)

1. **Colab:** open `09_demo_model_server.ipynb`, Runtime → Change runtime type → **GPU** (L4 best, T4 works), then
   **Run all**. It downloads both adapters from GitHub (no uploads), checks their hashes, writes answers to the test
   questions (saved to Drive `colab research/demo_server/`), and prints:

   ```
   MODEL_SERVER_URL = https://something.trycloudflare.com
   ```

   Keep the tab open. If Colab disconnects, Run all again: the link changes, so repeat step 2.

2. **Backend** (repo root, see `web/README.md` for the first-time setup), with the link:

   ```powershell
   cd backend
   $env:PYTHONPATH=".."; $env:MODEL_SERVER_URL="https://something.trycloudflare.com"
   uvicorn main:app --port 8000
   ```

   Check `http://localhost:8000/model-server/status`: `"available": true`.

3. **Web:** `cd web && npm run dev` (with `NEXT_PUBLIC_API_MODE=live` in `web/.env.local`), open `http://localhost:3000`.
   - **Elon Musk → Studio:** answers come from the trained Musk model; the footer says "our trained Musk model", and
     the right panel shows real tweets and interview passages on the same topic (the model does not read them).
   - **Jason Lemkin → Studio:** pick **DPO pass 2 (best)** (shown only when the model server is up), a blog, LinkedIn
     or X format, and a topic.

Without `MODEL_SERVER_URL` everything works as before (Elon: base model answering from retrieved passages through
Ollama; no DPO pass 2 option).

## Files

| File | What |
|---|---|
| `09_demo_model_server.ipynb` | The Colab model server (built by `build_notebook_demo_server.py`) |
| `selftest_demo_server.py` | CPU check: real GitHub download + both hash checks, the exact prompt / BOS / decoding per adapter, the HTTP API |
| `fake_model_server.py` | A stand-in server whose replies are labelled FAKE, for checking the UI without a GPU |

Expected speed on an L4: Elon answers a few seconds, LinkedIn / X drafts 10 to 30 seconds, a blog about a minute
(`BLOG_MAX_NEW_TOKENS`, 1,200 by default).
