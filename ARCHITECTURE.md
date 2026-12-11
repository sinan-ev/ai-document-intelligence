# Finalized architecture

FastAPI controls ingestion and execution. Streamlit provides original EML upload and presents progress, findings, evidence, and the verdict. Docker Compose coordinates local services. Python processing starts CPU-first, with one document at a time, bounded batches, and sequential model loading.

| Step | Tools | Responsibility and output |
|---|---|---|
| 1. Email acquisition and conversation reconstruction | Python email/MIME, hashlib, python-magic, pathlib | Store original EML and attachments with hashes. Reconstruct message order, quoted content, and attachment associations. |
| 2. Security scanning and file validation | ClamAV, FreshClam | Validate actual file types and scan using current signatures. Record scan status. Hold or quarantine failures before downstream processing. |
| 3. Intelligent PDF analysis and preprocessing | PyMuPDF, OpenCV, NumPy | Inventory every physical page and characterize text, images, layout, and candidate regions. Prepare only selected pages or regions. |
| 4. Adaptive multimodal extraction | PaddleOCR, PP-StructureV3, Docling, conditional PaddleOCR-VL | Route each selected page or region to the appropriate extractor. Retain raw values, table structure, footnotes, page IDs, and coordinates. |
| 5. Cross-validation and semantic reconstruction | Tesseract, Python, Pydantic | Check selected uncertain regions, reconcile evidence, and retain explicit failures or competing candidates. |
| 6. Structure-aware chunking | Docling HybridChunker and minimal extensions | Produce chunks with coverage checks, token-limit checks, source anchors, and parent-table links. |
| 7. Durable storage and findings | PostgreSQL, SQLAlchemy, Psycopg, Alembic, persistent file storage | Persist immutable source bytes and transactional metadata, entities, findings, versions, and processing states. |
| 8. Hybrid indexing and knowledge graph | BGE-M3, FlagEmbedding, pgvector, PostgreSQL full-text search, Neo4j, Cypher | Build vector and lexical indexes and project evidence-backed entities and relationships into the graph. Reconcile revisions and provenance. |
| 9. Autonomous task planning | GPT-OSS 120B through Groq, Python, Pydantic | Infer business requests from the full conversation and emit validated tasks, evidence needs, and candidate calculation intent. |
| 10. Retrieval and reranking | Vector search, SQL, keyword search, graph retrieval, reciprocal rank fusion (RRF), BGE Reranker v2 M3 | Combine candidate evidence and measure reranking benefits. Keep critical exact matches and contradictory evidence available. |
| 11. Reasoning and calculations | GPT-OSS, Python Decimal, reusable approved operations | Propose evidence and operands. Execute validated operations and retain intermediate results, source links, units, and scope. |
| 12. Verification and consolidated verdict | Deterministic Python validation and bounded selective AI reasoning | Confirm findings and calculations, preserve valid prior findings, and emit a cited verdict with uncertainty and unresolved conflicts. |
| 13. Independent evaluation and benchmarks | Pytest, Pandas, psutil, timing, logging, AI usage monitoring | Use independent expectations to measure coverage, extraction, retrieval, answers, failures, resource usage, time, tokens, and cost. |

## Data flow and service boundaries

Original EML and attachment hashes identify preserved source objects. Scan outcomes gate document analysis. Page and region IDs anchor extracted elements and facts. Those IDs follow chunks into PostgreSQL and support graph provenance and evidence in findings. The task planner consumes conversation records, then retrieval and calculation return evidence and traceable results for verification. Independent evaluation consumes outputs with separate reference material.

Run PostgreSQL and pgvector in one container and start with exact vector searches. Run ClamAV as a separate scanning stage and start Neo4j on demand. Use PostgreSQL records as the source for graph reconciliation. Retain BGE-M3 and benchmark its resource use before considering any substitution for user approval.

## Approved extraction environment isolation

Keep application orchestration, intake, and the UI in the main `.venv`. Extraction runs sequentially in two isolated local Python worker environments. Models and native libraries load only inside the worker that needs them.

| Environment | Responsibilities | OpenCV distribution |
|---|---|---|
| `.venv` | FastAPI, Streamlit, scan-gated intake and downstream orchestration | None for the current foundation |
| `.venv-paddle` | PyMuPDF and NumPy preprocessing, PaddleOCR, PP-StructureV3, conditional PaddleOCR-VL, and selective Tesseract integration | `opencv-contrib-python` only |
| `.venv-docling` | Docling with RapidOCR for document analysis, and Docling HybridChunker for semantic chunking | `opencv-python-headless` only |

Where a stage crosses an environment boundary, invoke the fixed worker interpreter with a local Python subprocess using argument lists. The orchestrator passes only scan-cleared inputs and their source IDs, page scope and hashes, without forwarding application credentials or private reference paths. Use a versioned, validated JSON request and response, with one structured response on stdout and sanitized diagnostics on stderr. Bound input, output and execution time. Treat crashes, timeouts, invalid responses and missing provenance as explicit failures. This does not add a worker server.

### Mandatory document-stage runtime gates

1. Confirm the worker interpreters and locks, exactly one OpenCV distribution per extraction environment, and safe native imports for OpenCV/NumPy, PyMuPDF and PaddlePaddle in the Paddle worker, and OpenCV/NumPy, Torch/TorchVision, Docling and RapidOCR in the Docling worker.
2. Run actual PaddleOCR and RapidOCR on scan-cleared synthetic image and rotated regions. Confirm Tesseract executable and language data availability and demonstrate selective cross-validation with a distinct OCR engine for the evidence being checked.
3. Run PP-StructureV3 and Docling table extraction on synthetic tables. Verify headers, merged cells, row and column associations, captions, footnotes, page regions and failure reporting.
4. Run HybridChunker over the extracted structures. Verify coverage, token limits, parent links, and exact source provenance.
5. Verify model inference on the selected local backend with measured CPU, RAM and latency. Exercise conditional PaddleOCR-VL on the approved backend before claiming support for that route. Record unavailable or failed capabilities explicitly.
6. Exercise the subprocess JSON contract end to end, including verified source identities, schema validation, stderr separation, timeout and crash handling, and rejection of malformed output. Verify that no secrets, quarantined attachments, or evaluation references cross the worker boundary.

Wheel resolution establishes dependency metadata compatibility. These runtime gates remain pending until document-stage execution is approved.
