FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt ./backend-requirements.txt
RUN pip install --no-cache-dir -r backend-requirements.txt

COPY generate.py ./
COPY spark_jobs/corpus_footer_scrub.py ./spark_jobs/corpus_footer_scrub.py
COPY spark_jobs/output_checks.py ./spark_jobs/output_checks.py
COPY formats/ ./formats/
COPY scripts/capture_personarag_smoke.py ./scripts/capture_personarag_smoke.py
COPY tools/ontology_smoke.py ./scripts/ontology_smoke.py
COPY tools/verify_ontology_release.py ./tools/verify_ontology_release.py
COPY backend/main.py ./main.py
COPY backend/ontology.py ./backend/ontology.py
COPY backend/ontology_contract.py ./backend/ontology_contract.py
COPY backend/ontology_relevance.py ./backend/ontology_relevance.py
COPY backend/ontology_screen.py ./backend/ontology_screen.py
COPY research/ontology_validation.py ./research/ontology_validation.py
COPY research/ontology_validation_v9.py ./research/ontology_validation_v9.py
COPY research/ontology_validation_v11.py ./research/ontology_validation_v11.py
COPY research/ontology_advice_anchor.py ./research/ontology_advice_anchor.py
COPY research/ontology_publication.py ./research/ontology_publication.py
COPY persona_pipeline/jobs/elon_rag.py ./persona_pipeline/jobs/elon_rag.py
COPY persona_pipeline/jobs/elon_chat.py ./persona_pipeline/jobs/elon_chat.py
COPY persona_pipeline/data/chroma_elon/ ./persona_pipeline/data/chroma_elon/

ENV CHROMA_USE_HTTP=true
ENV CHROMA_HOST=chroma
ENV CHROMA_PORT=8000
ENV CHROMA_COLLECTION_NAME=lemkin_content

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
