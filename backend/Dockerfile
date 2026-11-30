FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt ./backend-requirements.txt
RUN pip install --no-cache-dir -r backend-requirements.txt

COPY generate.py ./
COPY spark_jobs/corpus_footer_scrub.py ./spark_jobs/corpus_footer_scrub.py
COPY spark_jobs/output_checks.py ./spark_jobs/output_checks.py
COPY formats/ ./formats/
COPY scripts/capture_personarag_smoke.py ./scripts/capture_personarag_smoke.py
COPY backend/main.py ./main.py
# Elon Musk "ask" mode (POST /ask): Pukhraj's retrieval and answer code plus its Chroma index.
# main.py finds them in /app/persona_pipeline and works on a temporary copy of the index.
COPY persona_pipeline/jobs/elon_rag.py persona_pipeline/jobs/elon_chat.py ./persona_pipeline/jobs/
COPY persona_pipeline/data/chroma_elon/ ./persona_pipeline/data/chroma_elon/

ENV CHROMA_USE_HTTP=true
ENV CHROMA_HOST=chroma
ENV CHROMA_PORT=8000
ENV CHROMA_COLLECTION_NAME=lemkin_content
ENV ELON_JOBS_DIR=/app/persona_pipeline/jobs
ENV ELON_CHROMA_PATH=/app/persona_pipeline/data/chroma_elon

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
