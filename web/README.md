# Lemkin Studio (web)

The new frontend for the Jason Lemkin persona project. It replaces the Streamlit app
(`user_interface.py`) and is built for Linear issue **PUK-5**.

Stack: Next.js 16 (App Router), React 19, Tailwind CSS 4, Recharts. Node 22.

## Run it

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

By default the app runs in **demo mode**. It shows clearly labelled sample data, so you can see and
review the design with no backend. A banner on every page says so.

To use the real backend, copy `.env.example` to `.env.local` and set `NEXT_PUBLIC_API_MODE=live`. Keep
`NEXT_PUBLIC_API_BASE=/api` and `API_INTERNAL_URL=http://localhost:8000`: the browser talks to this app, and the app
relays to the backend, so no CORS setup is needed. Restart `npm run dev` after changing env files.

## Demo with the trained models

To show the trained Musk model and Kevin's Lemkin DPO pass 2 in this UI, run the Colab model server and set
`MODEL_SERVER_URL` for the backend: see [`../demo_server/README.md`](../demo_server/README.md).

## Test Elon Musk on the UI (live)

Everything it needs is on this branch: Pukhraj's retrieval and answer code (`persona_pipeline/jobs/elon_rag.py`,
`elon_chat.py`, with the Python 3.11 fix) and his Chroma index (`persona_pipeline/data/chroma_elon`).

1. **Ollama** running with a model: `ollama pull llama3.1` (about 5 GB of RAM). On a small laptop use
   `ollama pull llama3.2:3b` and set `ELON_GEN_MODEL=llama3.2:3b` in step 2.
2. **Backend** (Python 3.11), from the repo root:

   ```bash
   python -m venv .venv-backend
   # Windows: .venv-backend\Scriptsctivate     macOS/Linux: source .venv-backend/bin/activate
   pip install -r backend/requirements.txt
   cd backend
   # macOS/Linux:
   PYTHONPATH=.. uvicorn main:app --port 8000
   # Windows PowerShell:
   $env:PYTHONPATH=".."; uvicorn main:app --port 8000
   ```

   Check it: open `http://localhost:8000/health`. The first Elon question also downloads Chroma's small embedding
   model (about 80 MB), once.
3. **Web**, in a second terminal:

   ```bash
   cd web
   npm install
   cp .env.example .env.local     # Windows: copy .env.example .env.local
   # in .env.local set NEXT_PUBLIC_API_MODE=live
   npm run dev                    # http://localhost:3000
   ```

4. In the top bar pick **Elon Musk**, open **Studio**, ask a question (for example "Why do you want to make
   humanity multiplanetary?"). The top bar shows **Live API**, the answer is in his voice and labelled as an AI
   simulation, and the passages it came from are listed on the right.

If the page says "not connected yet", the backend is an older version without `POST /ask`. If it shows an error,
the message says which part is missing (pipeline, index or model).

With Docker, `docker compose -f docker-compose.aws.yml up` builds the backend image with the Elon code and index
included, and the web image in live mode.

## Look and feel

- Light theme by default (cool white and graphite, IBM Plex type, one blue accent) with a dark theme button in the top
  bar. Elon Musk mode uses a deep green accent instead.
  The choice is remembered in the browser.
- A persona switch (Jason Lemkin or Elon Musk) in the top bar changes the colours, the home page and the Studio.
  Lemkin writes drafts. Elon Musk is an interview mode: he answers in first person, in his voice, built only from
  his retrieved tweets and interview passages (shown beside the answer) and labelled as an AI simulation. It is
  served by `POST /ask` (see the contract). Demo mode shows labelled sample text instead.
- Studio: tap-to-fill idea chips and recent briefs, a brief-readiness meter, a typewriter reveal, a real elapsed
  timer while a draft is written, and tabs for Draft, Preview (post, thread, article or script layout), Checks and
  Sources. Ctrl or Cmd + Enter generates.
- Colours are CSS variables in `app/globals.css`. The theme and persona live in `lib/prefs.ts`, the persona
  settings in `lib/personas.ts`, animation helpers in `lib/motion.ts`. Motion is turned off for visitors who ask
  their system for reduced motion.

## Pages

| Route | What it does |
|---|---|
| `/` | Home and feature overview |
| `/generate` | Main page: format, brief, model, retrieved chunks, temperature, draft, copy and download as Markdown, retrieved sources |
| `/dashboard` | Corpus counts, key service status, recent drafts from this browser |
| `/sources` | Search and filter the knowledge base |
| `/evaluation` | Gold-rubric chart and the four-system comparison table |
| `/health` | Status of API, Ollama, Chroma, models, Airflow and MinIO |
| `/about` | Project explanation and team |

## How it connects to the backend

All backend calls live in `lib/api.ts`. Which endpoints exist today, and which are still needed, is in
[`../docs/FRONTEND_API_CONTRACT.md`](../docs/FRONTEND_API_CONTRACT.md). Where an endpoint is missing
the page shows an explanation instead of failing. Nothing on screen is made up in live mode.

## Checks

```bash
npm run lint
npm test           # API layer tests (vitest)
npm run build
```

## Not done yet

- Temperature is sent to the API but `generate.py` does not use it yet.
- Sources, models, statistics, dependency health and evaluation need the endpoints in the contract.
- The four-system evaluation comparison needs results from PUK-13.
- No Docker service yet. Add one once the team agrees which frontend to ship.
