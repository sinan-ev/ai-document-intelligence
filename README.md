# Autonomous Business Document Intelligence System

A local-first system for secure EML intake, document extraction, evidence-backed business findings, validated calculations and source-linked review. The intended workflow derives tasks from the email conversation; users do not provide a separate question set.

**Status:** active development; not yet release-accepted. The 13-stage architecture and major intake, extraction, storage, indexing, planning, retrieval, verification and frontend components are implemented. Full independent assessment accuracy and complete evidence coverage remain open. See [PROGRESS.md](PROGRESS.md) for dated checkpoints and known gaps. Do not interpret passing focused tests or a completed run as full acceptance.

## Architecture

The approved sequence is preserved in [ARCHITECTURE.md](ARCHITECTURE.md):

1. EML acquisition and conversation reconstruction
2. Attachment type validation and ClamAV scanning
3. PDF inventory and preprocessing
4. Adaptive native, OCR and table extraction
5. Cross-validation and semantic reconstruction
6. Structure-aware chunking
7. Durable revisioned storage
8. Vector, lexical and graph indexing
9. Autonomous task planning
10. Hybrid retrieval and reranking
11. Verified reasoning and Decimal calculations
12. Citation validation and consolidated verdict
13. Independent evaluation and performance measurement

The supported interfaces are **FastAPI**, **Streamlit** and **Docker Compose**. Storage and retrieval use **PostgreSQL with pgvector and full-text search**; **Neo4j** is an optional on-demand graph projection. The selected embedding and reranking models are **BGE-M3** and **BGE Reranker v2 M3**. Document processing uses **PyMuPDF, PaddleOCR, PP-StructureV3, Docling/HybridChunker** and selective **Tesseract** checks. PaddleOCR-VL is conditional on its measured runtime requirements. Reasoning uses **GPT-OSS 120B through Groq** only where authorized; calculations run through a validated Python `Decimal` operation registry.

## Local setup (Windows, Python 3.12)

1. Create the main application environment and install its pinned foundation dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements/foundation-win-py312.lock
   ```

2. Configure local secrets. Keep `.env` private and outside source control:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set strong values for `POSTGRES_PASSWORD`, `NEO4J_PASSWORD` and `INTAKE_API_KEY`. Set `GROQ_API_KEY` only for authorized model use. `DATA_DIR` defaults to the local `data` directory; use a private path outside the repository for runtime data when possible.

3. Start the required database and malware scanner. Neo4j is optional and can be started when graph operations are needed:

   ```powershell
   docker compose --env-file .env up -d postgres
   docker compose --env-file .env --profile scanner up -d clamav
   # Optional:
   docker compose --env-file .env --profile graph up -d neo4j
   docker compose --env-file .env --profile scanner --profile graph ps
   ```

   Intake remains fail-closed when ClamAV is unavailable or cannot complete a scan.

4. In separate terminals, start the API and UI:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
   ```

   Or use `scripts/start_app.ps1` after configuring `.env` and creating `.venv`. The API health endpoint is `http://127.0.0.1:8000/health`; Streamlit is at `http://127.0.0.1:8501`.

5. Upload an authorized EML through **Process Email**. The backend scans attachments before parsing them. Model use requires explicit authorization at the UI/API boundary and may consume quota. Do not put evaluator references or private assessment material in runtime inputs.

### Isolated document workers

Extraction environments are separate from the application environment to avoid conflicting OpenCV and native dependencies. Create `.venv-paddle` and install `requirements/paddle-win-py312.lock`; create `.venv-docling` and install `requirements/docling-win-py312.lock`. Use one worker/model at a time and follow the worker gates in [ARCHITECTURE.md](ARCHITECTURE.md). Model files and caches stay local and are never checked in.

## Tests and verification

Run focused synthetic checks from the project environment, for example:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_eml_intake.py tests/security/test_clamav_fail_closed.py -q
```

Database, scanner, model and large-document tests have separate runtime prerequisites; consult the test and assessment runbooks before enabling them. Preserve independent evaluation data outside the runtime and source repository. Current verified scope and limitations are recorded in [PROGRESS.md](PROGRESS.md).

## Security and repository hygiene

Original EML/PDF bytes, runtime evidence, checkpoints, indexes, model caches, virtual environments, credentials and evaluation references are local-only. `.gitignore` and `.dockerignore` exclude common sensitive and generated paths; review both before adding files. Do not commit `.env`, private documents, runtime directories, weights, logs or independent answer keys. Keep API and Streamlit bound to loopback for local use. Hosted mode is not release-ready until its documented authentication and run-ownership gates are implemented and verified.

## Project references

- [Requirements](REQUIREMENTS.md)
- [Finalized architecture](ARCHITECTURE.md)
- [Project context](PROJECT_CONTEXT.md)
- [Progress and limitations](PROGRESS.md)
- [Assessment runbook](ASSESSMENT_RUNBOOK.md)
- [Frontend deployment constraints](frontend/DEPLOYMENT.md)
- [Performance benchmark procedure](scripts/PERFORMANCE_BENCHMARK.md)
