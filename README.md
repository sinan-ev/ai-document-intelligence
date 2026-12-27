# Autonomous Business Document Intelligence System

Submit an original EML to reconstruct the conversation, scan and extract its PDF attachments, and generate a verdict with source citations and verified calculations. FastAPI runs the pipeline, Streamlit presents the results, and Docker Compose runs the local services. The [13-stage architecture](ARCHITECTURE.md) describes the processing and evidence boundaries.

Two saved production evidence revisions verified 9 of 9 findings on CPU. Each replay matched seven calculations and rendered PDF highlights for the PDF-backed findings. The latest verdict records 499 source exceptions across the 254-page document. Full extraction coverage and a cache-free production upload still require separate validation. See [project progress](PROGRESS.md) for the recorded checks.

## Installation on Windows

Use 64-bit Python 3.12, PowerShell and Docker with Compose. Run the installation from the repository root to create three isolated environments.

```powershell
py -3.12 -m venv .venv
py -3.12 -m venv .venv-paddle
py -3.12 -m venv .venv-docling

.\.venv\Scripts\python.exe -m pip install -r requirements/foundation-win-py312.lock -r requirements/storage-evaluation-win-py312.lock
.\.venv-paddle\Scripts\python.exe -m pip install -r requirements/paddle-win-py312.lock
.\.venv-docling\Scripts\python.exe -m pip install -r requirements/docling-win-py312.lock

.\.venv\Scripts\python.exe -m scripts.setup_windows_libmagic
.\.venv\Scripts\python.exe -m scripts.setup_embedding_worker
```

Run the asset setup commands to download the pinned BGE models into the local cache.

```powershell
.\.venv\Scripts\python.exe -m scripts.fetch_bge_m3_tokenizer
.\.venv\Scripts\python.exe -m scripts.fetch_bge_m3_model
.\.venv\Scripts\python.exe -m scripts.fetch_bge_reranker
```

Provision the approved OCR and layout assets before processing PDFs. The workers look for PaddleOCR and PP-StructureV3 models under `.cache/phase2ca/paddlex/official_models`, Docling assets under `.cache/phase2ca/docling`, and `tesseract.exe` plus `tessdata/eng.traineddata` under `.cache/phase2ca-corrective/distributions/tesseract`. The [runtime gates](ARCHITECTURE.md#mandatory-document-stage-runtime-gates) and [asset commissioning record](PROGRESS.md) describe worker isolation and model provisioning. The optional visual model has separate staging and runtime requirements.

## Configuration and startup

```powershell
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item .env.example .env }
```

Set `POSTGRES_PASSWORD` and `INTAKE_API_KEY` privately in `.env`. Set `NEO4J_PASSWORD` if using the graph service and `GROQ_API_KEY` for authorized model use. Set `DATA_DIR` to a private directory outside the repository and `COMPUTE_DEVICE=cpu` for the verified configuration. Match the Compose and application ports when using overrides.

```powershell
docker compose --env-file .env --profile scanner up -d postgres clamav
docker compose --env-file .env --profile scanner ps
.\.venv\Scripts\python.exe -m app.storage.postgres
```

Wait for PostgreSQL and ClamAV to report healthy before submitting an EML. ClamAV gates attachment processing. Start the graph profile when Neo4j is needed.

```powershell
powershell -NoProfile -File .\scripts\start_app.ps1 -SkipDocker -SkipGraph
```

The API health endpoint is `http://127.0.0.1:8000/health`. Open Streamlit at `http://127.0.0.1:8501`. The local frontend connects to API port 8000. For hosted deployment constraints, see [frontend deployment](frontend/DEPLOYMENT.md).

## Using the application

1. Open **Process Email** and select an authorized original EML.
2. Review the cloud-processing option before starting the full verdict workflow. Planning and reasoning may use Groq when authorized.
3. Follow processing progress. Open each saved finding to inspect the calculation and its email or PDF citations. Use the run history to reopen a saved verdict.

Use the [assessment runbook](ASSESSMENT_RUNBOOK.md) for controlled intake, processing and readback. Keep original assessment files and independent reference answers private and outside the application inputs unless the authorized source EML is being submitted.

## Tests

The regression command below assumes the worker environments and pinned runtime assets are staged. It excludes two tests that intentionally run live OCR on synthetic files. Leave live OCR, database and Groq test opt-ins unset for offline regression checks.

```powershell
.\.venv\Scripts\python.exe -m pytest tests evaluation -q -k "not test_interrupted_extraction_resumes_only_verified_completed_jobs_and_matches_uninterrupted and not test_checkpoint_resume_saves_time_after_ocr_interruption"
docker compose --env-file .env --profile scanner --profile graph config --quiet
```

Live tests may need the Windows worker environments, ClamAV, a disposable database and separately prepared synthetic inputs. See the [benchmark guide](scripts/PERFORMANCE_BENCHMARK.md) and [independent evaluation guide](evaluation/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `app/` | FastAPI and production document, evidence and verdict stages |
| `frontend/` | Streamlit UI, access rules and deployment notes |
| `migrations/`, `config/` | PostgreSQL migrations and ClamAV configuration |
| `requirements/`, `scripts/` | Windows dependency pins, setup, launch and benchmark tools |
| `tests/`, `evaluation/` | Regression tests, synthetic fixtures and independent evaluation tools |

Keep private EMLs and PDFs, `.env`, credentials, model caches, virtual environments, logs, databases, and saved runtime evidence outside the submission. The [requirements](REQUIREMENTS.md) and [project context](PROJECT_CONTEXT.md) describe acceptance and deployment scope.
