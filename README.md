# Autonomous Business Document Intelligence System

An evidence-grounded, security-gated document intelligence system that ingests original `.eml` files, reconstructs email threads, scans MIME attachments with ClamAV before parsing, extracts PDF text/tables/charts/visual relationships, indexes semantic chunks into PostgreSQL (`pgvector` + full-text) and Neo4j, plans autonomous business tasks via Groq (`openai/gpt-oss-120b`), executes validated `Decimal` calculations, verifies claims with source-coordinate previews, and supports contextual follow-up Q&A and offline evaluation.

See [requirements](REQUIREMENTS.md), [architecture](ARCHITECTURE.md), [progress](PROGRESS.md), and [performance benchmark procedure](scripts/PERFORMANCE_BENCHMARK.md).

## Architecture and features (13-stage pipeline)

| Stage | Responsibility | Key technologies |
|---|---|---|
| 1. Secure EML intake | Conversation reconstruction, MIME extraction, SHA-256 & type verification | Python `email`/MIME, `hashlib`, `python-magic`, `pathlib` |
| 2. Malware scanning | Fail-closed attachment & nested-EML scanning before downstream access | ClamAV, FreshClam (loopback TCP `3310`) |
| 3. PDF analysis & preprocessing | Physical page inventory, native/raster classification, affine coordinate maps | PyMuPDF, OpenCV, NumPy |
| 4. Adaptive extraction | Native-first routing + OCR, layout/tables, conditional visual reasoning | PyMuPDF, PaddleOCR, PP-StructureV3, Docling, conditional PaddleOCR-VL |
| 5. Cross-validation & reconstruction | Selective conflicting/empty cell verification, table/footnote/chronology linking | Tesseract, Python, Pydantic |
| 6. Semantic chunking | Structure-aware chunking with token-budget and character-ownership checks | Docling `HybridChunker`, BGE-M3 tokenizer |
| 7. Durable storage & findings | Transactional persistence, immutable source bytes, revisions, idempotent readback | PostgreSQL, SQLAlchemy, Psycopg, Alembic |
| 8. Hybrid indexing & graph | Dense vectors, lexical search, and evidence-backed entity/relationship projection | BGE-M3 (`FlagEmbedding`), `pgvector`, PostgreSQL FTS, Neo4j |
| 9. Autonomous task planning | Conversation-driven business task extraction with prompt-injection protection | Groq (`openai/gpt-oss-120b`), structured Pydantic outputs |
| 10. Retrieval & reranking | Hybrid SQL + vector + FTS + graph retrieval, RRF, reranking, context expansion | Reciprocal Rank Fusion, BGE Reranker v2 M3 |
| 11. Deterministic calculations | Validated operation registry with period, unit, currency, sign, and scope checks | Python `Decimal`, approved operation registry |
| 12. Verification & verdict | Evidence-grounded claim verification, abstention on unsupported claims, citations | Deterministic Python verifier + bounded AI |
| 13. Independent evaluation | Offline scoring, coverage, retrieval checks, timing, RAM, and token/cost telemetry | `pytest`, Pandas, `psutil`, `app/core/performance.py` |

Frontend: Streamlit (`frontend/streamlit_app.py`) with 6 pages (`Home`, `Process Email`, `AI Analysis`, `Ask AI`, `Document History`, `Evaluation`), inline claim-level PDF coordinate previews, and 4 access modes (`local`, `trusted`, `demo`, `hosted`).

## Quick application startup

Always use the pinned project virtual environment (`.venv\Scripts\python.exe`), not global Python.

1. **Start infrastructure services** (from the project root, with `.env` populated):
```powershell
docker compose --env-file .env up -d postgres
docker compose --env-file .env --profile scanner up -d --no-deps clamav
# Optional on-demand graph service:
docker compose --env-file .env --profile graph up -d --no-deps neo4j
```
Verify container health with `docker compose --env-file .env --profile '*' ps`.

2. **Start FastAPI backend and Streamlit frontend** (two separate terminals, or use the startup helper):

Backend:
```powershell
.\.venv\Scripts\python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Frontend:
```powershell
.\.venv\Scripts\python.exe -B -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
Or launch Docker services (`postgres`, `clamav`, `neo4j`), FastAPI, and Streamlit together with one command:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_app.ps1
```
Pass `-DryRun` to inspect commands without starting processes, `-SkipDocker` if containers are already managed by another user session, `-SkipGraph` to omit Neo4j, or `-FrontendMode trusted` for direct local dashboard access. Local development overrides can be passed via `-DataDir D:\DocIntelRuntimeData -PostgresPort 15432 -ClamavTimeoutSeconds 420 -PaddleVlEnabled true`.

3. **Verify service health**:
- FastAPI: `GET http://127.0.0.1:8000/health` returns `{"status":"ok","scope":"application"}` (allow ~7–10 s for cold module import).
- Streamlit: `GET http://127.0.0.1:8501/_stcore/health` returns HTTP 200; UI opens at `http://127.0.0.1:8501`.

### Required environment variables

Copy [.env.example](.env.example) to `.env` and set required secrets (`POSTGRES_PASSWORD`, `NEO4J_PASSWORD`, `INTAKE_API_KEY`, `GROQ_API_KEY`). Portable defaults live in `.env.example` (`DATA_DIR=data`, `POSTGRES_PORT=5432`, `CLAMAV_TIMEOUT_SECONDS=120`, `PADDLE_VL_ENABLED=false`, `DOCINTEL_FRONTEND_MODE=local`).

Example local assessment-laptop overrides (set in shell or `.env` as appropriate; not hardcoded defaults):
- `DATA_DIR=D:\DocIntelRuntimeData`
- `POSTGRES_PORT=15432`
- `CLAMAV_TIMEOUT_SECONDS=420`
- `PADDLE_VL_ENABLED=true`
- `DOCINTEL_FRONTEND_MODE=trusted` (requires direct loopback access and matching `Host`/`Origin` headers)

## Local Windows setup

From the project root in PowerShell, use Windows x64 and Python 3.12. The lock was resolved and tested with Python 3.12.10.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/foundation-win-py312.lock
.\.venv\Scripts\python.exe scripts/setup_windows_libmagic.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

The libmagic provisioner verifies the pinned [MSYS2 packages](https://packages.msys2.org/packages/mingw-w64-x86_64-libmagic), installs their DLLs and magic database within the virtual environment, and checks a synthetic PDF signature through `python-magic`. It does not require a global install. For later Windows ingestion integration, load the DLLs from `.venv/libmagic/bin` and select `.venv/libmagic/share/misc/magic.mgc` explicitly. On Linux the binding requires the platform's libmagic and database.

Use [.env.example](.env.example) as a template. The application reads the existing project `.env`, with nonblank file values taking precedence over process settings for local runs. Explicit constructor values take precedence in tests. Secrets are optional for the health check. Storage defaults to the five configured children of `data/`, and child paths must remain separate and under that root. The application rejects roots overlapping the assessment and evaluation references. The defaults use CPU, one document worker, and small independent model batches. Request and scan timeouts and input size limits are listed in the template.

## Restricted runtime browser review

Use two PowerShell sessions signed in as `SINAN\DocIntelRuntime`. Keep the existing PostgreSQL service available on port 15432. For a new upload, the operator also needs to make ClamAV and Neo4j available. Opening a saved run uses committed results and does not execute extraction or call Groq.

FastAPI session:

```powershell
Set-Location 'D:\email - task'
whoami
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
$env:POSTGRES_PORT = '15432'
$env:PADDLE_VL_ENABLED = 'true'
.\.venv\Scripts\python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Streamlit session:

```powershell
Set-Location 'D:\email - task'
whoami
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
.\.venv\Scripts\python.exe -B -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --theme.base light --theme.primaryColor '#174EBE'
```

Open [Streamlit](http://127.0.0.1:8501). In another trusted PowerShell terminal under the runtime account, set the same workspace and `DATA_DIR`, then paste the approval command shown in your own browser tab. Click **Confirm local approval** in that tab. The displayed request ID is public. The command reads the API credential from the private configuration, creates a short-lived one-use approval, and never prints the credential. A browser session expires after one hour or on sign-out. Keep both servers on loopback with the default CORS and XSRF protection enabled.

The frontend entry point is `frontend/streamlit_app.py`. Its distinct name lets Streamlit resolve imports from the backend `app` package when running a browser session.

See the [performance benchmark procedure](scripts/PERFORMANCE_BENCHMARK.md) for opt-in stage telemetry and the reproducible 254-page synthetic fixture.

For a read-only local demo, set `DOCINTEL_FRONTEND_MODE=demo`, `DOCINTEL_DEMO_RUN_ID` and `DOCINTEL_DEMO_EMAIL_SHA256` in the Streamlit terminal before running the same command. Use the run ID and original EML hash from the approved saved synthetic intake receipt. Open the exact loopback URL above. The demo opens Home directly and only permits authenticated reads for that review. Use the authenticated `local` mode for uploads, resume and Ask AI. Do not put the demo behind a proxy or expose its port.

For an interactive local walkthrough, use `-FrontendMode trusted` with the startup helper. Open exactly `http://127.0.0.1:8501`. This mode skips the terminal approval screen and gives the direct local browser the authorized workspace. It requires matching loopback Host and Origin headers, CORS and XSRF protection, and rejects forwarding headers and non-loopback connections. Keep the listener off proxies and tunnels. Upload and Ask AI still require explicit cloud consent, and attachments still go through the API scanner.

Choose **Document History** and select a saved synthetic review. Search the displayed history page by email subject, attachment filename, status or run ID. Open **AI Analysis** for the verdict, extracted evidence and original source previews. Viewing saved evidence requires neither an upload nor cloud consent. **Evaluation** shows measured execution evidence and labels unmeasured values. Independent accuracy and regression results remain offline. **Ask AI** accepts follow-up questions about a selected indexed attachment after explicit Groq consent. It uses the committed revision and preserves the original verdict.

Open **Claim evidence** below a finding for a cited original PDF page. Calculations have their own **Calculation operand evidence**, including original cells behind derived operands. The interface labels reconstructed values and generated charts separately. When the source page is verified but a precise outline is unavailable, it shows the unmarked page and explains the limitation. A figure-level outline identifies only the entire region.

See [frontend deployment](frontend/DEPLOYMENT.md) for Community Cloud configuration, hosted authorization gates, and the follow-up integration contract. The sidebar API status check is also available directly at [FastAPI health](http://127.0.0.1:8000/health).

Use **Process Email** only for an authorized new EML. Streamlit may stage a selected file locally. The disclosure beside **Process Email** explains that clicking the button authorizes sending email content and selected evidence to Groq after malware clearance. A new Groq call may consume quota or incur charges. Progress follows backend stage events and measured counts. Refresh the run URL to reconnect. After a worker interruption, resume from the progress screen using the existing scan-cleared receipt. The committed report opens automatically. Independent evaluation runs separately. Committed verdicts are read back from PostgreSQL. A preview renders a bounded PNG from the verified original PDF and outlines the selected citation box. Page and document JSON retain raw evidence and limitations.

## Authorized EML intake

Set a private, random `INTAKE_API_KEY` in the local .env before opening intake. Keep both application services on loopback. Streamlit reads the credential server-side after local browser approval. API clients send the original EML bytes to `POST /intake/eml` with a Bearer token, `Content-Type: message/rfc822`, and `X-EML-Filename` containing the percent-encoded EML basename. The API enforces the configured limits on actual received bytes and MIME contents. With no token configured, intake is closed.

The API returns HTTP 201 for a scan-cleared intake, 422 for an invalid EML, and 423 for a held run. A receipt includes run and attachment IDs, SHA-256 hashes, sizes, and scan results. Email text and user-provided attachment names stay in the private manifest. Bytes remain under a generated run directory in quarantine until all attachments have verified clean results. The application publishes the run by moving the completed directory to managed originals. Downstream callers use `open_clean_attachment`, which checks the published receipt and verifies the stored bytes before yielding a handle.

Use authorized `GET /intake/{run_id}` to read the durable receipt. The receipt includes selected envelope metadata; raw body and quoted regions stay private. Identical EML bytes reuse the same completed receipt, including held receipts. An interrupted write can leave a quarantine directory requiring operator review. Quoted and forwarded regions have uncertain boundaries; comparable explicit timestamps are recorded separately from inferred message relationships.

Nested multipart envelopes and supported attached EMLs preserve original MIME paths. The parser extracts nested `message/rfc822` bodies from wire boundaries and decodes supported Base64 envelopes. The nested message and its descendant attachments each have their own integrity record and scan requirement. Unsupported compound forms, including nested messages with no descendant assets, are rejected with the original EML retained. Empty attachments and non-clean scan results cannot be published. If the host refuses a decoded attachment write, the application keeps the original EML in quarantine, records the separate-file retention failure, and scans the decoded bytes in memory without retrying the refused write.

Resubmit identical bytes to recover a run interrupted after a complete original EML write. An OS file lock prevents competing attempts. Intake verifies the quarantined original against the repeated upload, retains interrupted artifacts separately, and rescans every attachment in a fresh attempt directory. A temporary manifest cannot publish a receipt. Missing or damaged checkpoints require operator review.

### Scanner startup and runtime tests

Start only ClamAV in a separate PowerShell terminal when scanner work is approved. Compose reads the local .env for database and graph interpolation even though this command starts neither database service.

```powershell
docker compose --profile scanner up -d --no-deps clamav
docker compose --profile scanner ps
```

FreshClam updates signatures in a persistent volume. Clamd listens on loopback port 3310 from the host and scans attachment streams under the configured 64 MiB stream and per-file limits. The application checks the loaded database timestamp against `CLAMAV_MAX_SIGNATURE_AGE_HOURS` (72 hours by default). Clamd alerts on reached scan limits and encrypted content, which the intake holds without publishing.

Start ClamAV for scan work and verify daemon connectivity, signature freshness and a known clean control. Once active uploads and scans finish, stop only the scanner if it is idle to free RAM. An unavailable daemon leaves new attachments held. Restart and recheck readiness before accepting new scans. Schedule heavyweight extraction workers sequentially when that stage is approved.

Run the opt-in live tests with only the authorized synthetic EML and EICAR test string. Local antivirus settings should remain in effect.

```powershell
$env:RUN_CLAMAV_RUNTIME_TESTS = '1'
.\.venv\Scripts\python.exe -B -m pytest -q
```

## Approved extraction environments

The main `.venv` continues to run the application and orchestration. Use separate Windows x64 Python 3.12 environments for the extraction workers.

| Environment and lock | Scope |
|---|---|
| `.venv-paddle` · [Paddle worker lock](requirements/paddle-win-py312.lock) | PyMuPDF, NumPy, OpenCV Contrib, CPU PaddlePaddle, PaddleOCR, PP-StructureV3, conditional PaddleOCR-VL and selective Tesseract via pytesseract. Tesseract and language data are external prerequisites. |
| `.venv-docling` · [Docling worker lock](requirements/docling-win-py312.lock) | Docling, RapidOCR with ONNX Runtime CPU, HybridChunker, OpenCV Headless and pinned CPU PyTorch/TorchVision wheels. |

Each worker lock is resolved separately against the tested foundation versions. Install a worker lock only in its named environment after document-stage approval. The standalone `documents` lock is retained for the earlier compatibility comparison. The approved workers use the two locks above. Their OpenCV wheels share `cv2`, so installing the locks together would collide. [Required runtime gates](ARCHITECTURE.md#mandatory-document-stage-runtime-gates) cover native loads, OCR, layout and table extraction, chunking, model inference and validated subprocess JSON communication.

Other deferred groups remain independent of the extraction worker setup.

| Group | Scope |
|---|---|
| [storage and evaluation](requirements/storage-evaluation-win-py312.lock) | Windows dependency resolution for SQLAlchemy, Psycopg, Alembic, pgvector, Neo4j, pytest, Pandas, and psutil. Service connectivity and runtime compatibility are deferred. |
| [models](requirements/models-win-py312.lock) | PyTorch and FlagEmbedding. The selected [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) embedder and [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) are model identifiers. The lock pins the official Windows CPU wheel with its checksum. |

Phase 2C-A verifies the Windows worker environments independently. See [progress](PROGRESS.md#phase-2c-a-extraction-environment-readiness) for the observed package, model and inference results. NumPy and Pandas remain pinned as Streamlit dependencies in the main environment.

To check local worker selection and the JSON handshake from the main environment, run:

```powershell
.\.venv\Scripts\python.exe -c "from app.extraction.worker_client import probe_worker; print(probe_worker('paddle')); print(probe_worker('docling'))"
```

Run the workers sequentially on CPU. Scan synthetic artifacts through intake before worker tests and read verified bytes through the clean-attachment gate. Keep worker model caches under the ignored `.cache/phase2ca/` directory on D:. Start ClamAV before intake and confirm readiness. Check the scanner has no active or queued scans before stopping it. Subsequent scans fail closed while it is stopped.

The handshake accepts only a probe operation. Document transfer, extraction routing and the Step 06 BGE-M3 tokenizer checks belong to later implementation stages.

### Local Tesseract readiness

The Paddle worker verified English OCR with the UB Mannheim x64 build `5.5.3.20260724`, extracted locally on D: from the upstream release archive. No installer was run. The executable and English data are under `.cache/phase2ca-corrective/distributions/tesseract/`. Configure `pytesseract.pytesseract.tesseract_cmd` with that executable's absolute path and set `TESSDATA_PREFIX` within the worker process to its `tessdata` directory. This works with workspace write and execute permissions and uses the existing PATH. Use only scan-cleared inputs for OCR. [Windows build](https://github.com/tesseract-ocr/tesseract/releases/tag/5.5.3) · [English traineddata](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/eng.traineddata)

The corrective PP-StructureV3 test exercised layout, OCR, table recognition and structured output in one CPU run. See [progress](PROGRESS.md#phase-2c-a-corrective-runtime-verification) for the exact result and remaining header, footnote and ordering limitations. PaddleOCR-VL-1.5 remains conditional on measured memory headroom and a supported runtime.

## Step 03 PDF analysis

After authorized EML intake returns an accepted run and a PDF attachment ID, use `POST /intake/{run_id}/attachments/{document_id}/pdf-analysis` with the same intake bearer token. The optional JSON body accepts analysis options. The API rechecks the clean receipt and original SHA-256 on every call, including readback. A held, changed or unsupported attachment cannot invoke the worker. ClamAV must be ready for new intake. An already verified receipt can be analyzed after the scanner stops.

The main environment stages verified bytes and starts the fixed Paddle interpreter. The worker loads PyMuPDF, OpenCV and NumPy. It enumerates physical pages, records observations and uncertainty, and proposes extraction routes. It runs one PDF at a time. The application publishes a checksummed manifest and its images together under `data/processed/pdf-analysis/<run>/<revision>/`. Identical requests reuse verified results. Worker failures before publication can be retried. A hard interruption can leave a private pending directory, which readers ignore. The revision includes the attachment hash, analysis options and page limit.

| Option | Default and effect |
|---|---|
| `dpi`, `max_pixels` | 120 dpi and 8 million pixels per render. Oversized renders produce explicit page failures. |
| `max_artifact_bytes` | 256 MiB of generated images per analysis. |
| `min_native_chars`, `substantial_raster` | 35 visible characters and 15% image coverage. Sparse or competing native layers are marked for review. |
| `min_skew_degrees`, `max_skew_degrees` | 0.7° through 12° for consistent near-horizontal line evidence. Ambiguous orientation is left for later review. |
| `blank_ink_fraction` | Below 0.1% contrasting pixels is a near-blank signal for image pages. |
| `enhance_low_contrast`, `grayscale_raster` | Conditional local contrast enhancement enabled. Grayscale disabled by default. |

The manifest distinguishes observed text, image coverage, rotation and page boxes from inferred grid, chart and column candidates. Raw renders are preserved. Derived crops, rotation normalization and deskew carry affine maps in both directions between source points and image pixels. Source points are relative to the unrotated visible CropBox with a top-left origin. A separate matrix maps PDF user coordinates to this frame. The manifest validates inverse composition to `1e-5`, and synthetic tests verify source point round trips to 0.005 pt. Pixel sampling and rounding still limit visual precision.

The plan recommends PyMuPDF for native text, PaddleOCR for raster text, PP-StructureV3 or Docling for table candidates, and Tesseract for selected checks. Complex visual candidates that require PaddleOCR-VL are marked blocked. A successful analysis receipt records planning and page coverage. OCR, extraction and semantic reconstruction have separate acceptance checks in Steps 04 and 05.

Run the Step 03 synthetic controls with the ready local scanner and installed Paddle worker.

```powershell
$env:RUN_CLAMAV_RUNTIME_TESTS = '1'
.\.venv\Scripts\python.exe -m pytest -q tests/integration/test_pdf_analysis.py tests/unit/test_pdf_analysis_receipt.py
```

## Step 04 adaptive extraction

Use `POST /intake/{run_id}/attachments/{document_id}/pdf-extraction` with the intake bearer token and the optional Step 03 analysis options. The endpoint reopens the verified original, reads the checksummed Step 03 receipt, and verifies the analysis images before passing them to a worker. Results are saved atomically under `data/processed/pdf-extraction/<run>/<revision>/`. Repeating an identical request reads back the checksummed receipt. An interrupted attempt that never publishes can restart from the same verified source.

The extractor reads native spans once, sends uncovered raster areas to PaddleOCR, and sends detected table regions to Docling or PP-StructureV3. It tries the approved alternate table route when the first yields no usable table or its cell order conflicts with the source geometry. The original tool readings remain available for review. Tesseract English is a recovery route for unsuccessful raster OCR. Readings retain text strings, source geometry, tool and page provenance. Structured tables keep cell coordinates, row and column positions, spans, and reported header flags. Visual assets remain linked by their analysis image hashes. Missing content, incomplete coordinates and blocked PaddleOCR-VL regions stay visible in the receipt. Step 05 will handle semantic reconciliation.

The workers use the local model paths verified in Phase 2C-A and run sequentially. To prepare and run the focused checks, start ClamAV, confirm readiness, and run the preparation command below. Once preparation and other scans have finished, stop ClamAV before the model checks.

```powershell
.\.venv\Scripts\python.exe -m tests.fixture_generators.prepare_step04_cases .cache/step04-test
$env:STEP04_TEST_DATA = (Resolve-Path .cache/step04-test).Path
.\.venv\Scripts\python.exe -m pytest -q tests/integration/test_pdf_extraction.py tests/unit/test_pdf_extraction_contract.py
```

The business acceptance reference is test-only and must exist at `tests/references/synthetic_expected.json` for the comparison. The runtime does not load test references.

## Steps 05–06 reconstruction and chunking

Use the intake bearer token with `POST /intake/{run_id}/attachments/{document_id}/pdf-reconstruction` and `POST /intake/{run_id}/attachments/{document_id}/pdf-chunks`. Both accept the optional analysis options used in Step 04. Chunking accepts a `budget` query parameter from 64 to 8,192 (default 512), including BGE-M3 special tokens. Each stage verifies its parent evidence and publishes a checksummed local receipt. Repeating the request reuses that receipt.

Reconstruction retains original evidence IDs and page coordinates while linking cell spans, headers, literal values, reported units, periods and footnotes. Cross-page table links are candidates inferred from matching headers and source geometry. Confirmed email date relationships preserve conversation order and MIME provenance. Unresolved conflicting text and blocked visuals remain explicit. Tesseract reviews at most six conflicting or empty cells per document, once per selected cell.

The Docling worker uses HybridChunker to propose group boundaries and the official pinned BGE-M3 tokenizer to verify each final chunk. Exact character ranges establish which source material each chunk owns. Parent tables and nearby headers, notes and unit declarations are linked as context and do not add duplicate owned content. Oversized units split without character loss. The receipt accounts for every reconstructed unit via owned fragments, a linked table parent or an explicit failure. Raw extraction alternatives remain in the evidence chain.

```powershell
.\.venv\Scripts\python.exe scripts/fetch_bge_m3_tokenizer.py
$env:STEP04_TEST_DATA = (Resolve-Path .cache/step04-test).Path
.\.venv\Scripts\python.exe -m pytest -q tests/integration/test_prepared_document.py tests/unit/test_reconstruction.py
```

Use the same prepared synthetic directory from Step 04. The setup fetches tokenizer data only. Embeddings and database persistence belong to later steps. [BGE-M3 model and limits](https://huggingface.co/BAAI/bge-m3) · [Docling chunking](https://docling-project.github.io/docling/concepts/chunking/)

## Compose validation

Keep `POSTGRES_PASSWORD` and `NEO4J_PASSWORD` in the private `.env`. The project .env takes precedence in application settings, while Compose can read overrides from the shell. Use a shell without old service overrides when checking or starting the project. Compose interpolates both credentials even when their profiles are inactive. Validate quietly so it does not display resolved secrets.

```powershell
docker compose --env-file .env --profile '*' config --quiet
```

PostgreSQL with pgvector is the default service. ClamAV with FreshClam uses the `scanner` profile, and Neo4j Community uses the `graph` profile. Mappings bind only to loopback and use named volumes.

## Verification and performance evidence

- **Frozen verified candidate (`a4bd976`)**: Previously reported 154 passed and 39 skipped tests on its recorded synthetic/offline scope, plus 130 live synthetic regression tests and 4/4 live synthetic follow-up checks.
- **Submission candidate (`perf/instrumentation-and-benchmark`)**:
  - **Verified offline suite**: `168 passed, 0 failed, 39 skipped` (`pytest -q`, including unit, security, frontend evidence, Streamlit WebSocket/entrypoint, performance instrumentation, and native-geometry routing tests; live DB/ClamAV/Groq/`STEP04_TEST_DATA` tests skipped).
  - **Added capabilities**: Opt-in stage telemetry (`DOCINTEL_PERFORMANCE_TRACE=1` in `app/core/performance.py`), reproducible 254-page synthetic benchmark harness (`scripts/performance_benchmark.py`, `tests/fixture_generators/generate_scale_benchmark.py`), conservative native vector table/bar-chart geometry routing (`app/extraction/native_geometry.py`, `resolve_native_jobs`), updated 6-page UI with `trusted` and `demo` modes, and startup helper (`scripts/start_app.ps1`).
  - **Measured synthetic baseline (prior baseline; unoptimized path)**: 20-page mixed document took 269.4 s for analysis and extraction (5.13 s analysis + 264.28 s extraction); CPU visual inference measured 35.40–46.47 s per job (5.52–5.70 s model load); query embedding measured 13.59 s (11.39 s in a later synthetic run); document embedding 17.80 s; reranking 55.21–85.95 s. Extrapolated document-stage estimate for 254 mixed pages is 72–92 minutes.
  - **Pending / unverified**: Full-scale 254-page synthetic benchmark execution, persistent model workers, batched embeddings/reranking, the 5–15 minute end-to-end target, live Docker/ClamAV/PostgreSQL/Neo4j integration on this branch, and independent financial accuracy grading all remain pending.

## Security controls and known limitations

- **Fail-closed malware gate**: ClamAV/FreshClam scans all decoded MIME attachments and nested messages before parsing or rendering. Unsafe, encrypted, limit-exceeded, or unscannable inputs are held in quarantine without downstream access.
- **Access & isolation**: Bearer token authentication is required on all intake, workflow, evidence, and Ask AI endpoints (`INTAKE_API_KEY`). `DOCINTEL_FRONTEND_MODE=trusted` is restricted to direct loopback access; `hosted` mode requires OIDC and run-owner authorization; `demo` mode is strictly read-only for one explicitly configured synthetic run. Email/PDF content and model outputs are treated as untrusted data.
- **Confidentiality & evaluation isolation**: `.env`, `assessment/`, `tests/references/`, `.venv*`, `.cache/`, `data/`, and `logs/` are excluded from Git and Docker build contexts. Independent reference material must never enter runtime inputs or external AI requests.
- **Known limitations**:
  - Full financial assessment accuracy has **not** been independently established or claimed. The registered financial EML completed malware-scanned intake (HTTP 201, verified hashes); downstream revision and verdict creation remain pending separate authorization and an independently frozen grading population.
  - Cold FastAPI import (`app.main`) takes ~7 s on the local CPU environment; allow up to 15–30 s before polling `/health`.
  - Unclassified visual regions and fine-grained chart bar/arrow-edge coordinates without independent native grounding remain explicitly flagged as partial/blocked or region-scoped.
