# Elon Musk page with the trained Musk model (CPU / Docker / AWS)

The Elon Musk page can answer with our best Musk model: Llama 3.1 8B + the Musk SFT LoRA adapter, trained on his
tweets and 883 real interview answers (val: "sounds like Elon" 0.78 vs his real tweets 0.76; details on branch
`vb-musk-dpo-data`, `musk_dpo/reports/RESULTS_ROUND3_SFT.md`). It runs in the existing Ollama container. No GPU is
needed; answers just take longer.

## Steps (Docker on the EC2 host, from the repo root)

1. Download and check the adapter (about 170 MB; uses GitHub's public LFS link, no git-lfs needed):

   ```bash
   python models/elon-sft/fetch_adapter.py
   ```

2. Create the Ollama model (`./models` is already mounted read-only at `/models` in the `ollama` container):

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.aws.yml exec ollama ollama pull llama3.1:8b
   docker compose -f docker-compose.yml -f docker-compose.aws.yml exec ollama ollama create elon-sft -f /models/elon-sft/Modelfile
   ```

3. Turn it on for the backend: add `ELON_SFT_MODEL=elon-sft` to `.env`, then

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.aws.yml up -d backend
   ```

4. Check: the Elon Musk page footer says "our trained Musk model", and the right panel says the passages are shown
   for comparison.

Without `ELON_SFT_MODEL` the page works as before (base Llama answering from retrieved passages).

## What to expect

- **Speed (CPU):** roughly 15 to 60 seconds per answer on a 4 to 8 vCPU instance; the first answer after a restart
  also loads the model (about 5 GB). Needs about 6 GB of free RAM for this model (16 GB instance recommended with the
  rest of the stack).
- **Quality:** the same trained adapter and the exact training instruction and settings. Ollama's 4-bit base differs
  slightly from the 4-bit base used in training, so answers can differ a little from the measured ones.
- **Political questions** (elections, parties, politicians) are answered with a labelled "not answered" message and
  never reach the model (`ELON_POLITICS_FILTER=false` turns this off).

## Files

| File | What |
|---|---|
| `Modelfile` | `llama3.1:8b` + `ADAPTER /models/elon-sft/adapter`, the exact training chat format, temperature 0.7, top-p 0.9, no repetition penalty, up to 300 tokens |
| `fetch_adapter.py` | Downloads `adapter_model.safetensors` and `adapter_config.json` and checks their sha256 against `musk_dpo/handoff/sft/IDENTITY.json` |
| `adapter/` | Created by `fetch_adapter.py`; not committed (Git LFS lives on `vb-musk-dpo-data`) |
