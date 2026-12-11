# Autonomous Business Document Intelligence System

Developer is Muhammed Sinan EV. Target completion is 12 December 2026. The local workspace is `D:\email - task`.

The user uploads an original EML. The system reconstructs the conversation, identifies attachments, scans them before processing, extracts and preserves readable content, and stores and indexes the results. It determines what business requests apply, retrieves evidence, performs validated calculations, and returns a consolidated business verdict with evidence and any unresolved gaps. The same workflow must operate on unseen business cases without manual questions.

The supplied financial ticket is an assessment case. The original brief has been reconciled in [REQUIREMENTS.md](REQUIREMENTS.md), and the EML is registered for a later authorized run. Independent reference answers must stay outside the runtime pipeline. The 100% accuracy requirement applies to the finite assessment set, whose independent grading populations must be frozen before scoring.

## Scope and constraints

Prakash's latest requirements govern implementation decisions. Begin with one small synthetic ticket and independently defined expectations. Demonstrate that complete flow before scaling to the financial document and eventually freezing the implementation for unseen-ticket examination.

The stack is FastAPI, Streamlit, Docker Compose, PostgreSQL with pgvector, and on-demand Neo4j. Preserve the finalized extraction and reasoning stack described in [ARCHITECTURE.md](ARCHITECTURE.md). Keep work reproducible and evidence verifiable. Protect assessment material, quarantined attachments, secrets, and sensitive telemetry.

## Development environment

HP Victus laptop, Windows 11 Home, Intel Core i5-13420H (8 physical cores, 12 logical cores), approximately 16 GB physical RAM, RTX 2050 with 4 GB VRAM, Python 3.12.10, Git, Docker Compose, and WSL 2. Readiness measurements were 2.77 GiB available RAM, 151.86 GiB free on D:, and 20.47 GiB free on C:. Virtual environments, pip, and CPU PyTorch passed readiness checks. Docker Engine was unavailable at readiness, and GPU framework compatibility remains unverified.

Use a clean virtual environment and CPU-first processing. Keep service and model concurrency low. Check current resources and Docker availability before container or model work. Source the Groq key from .env and validate actual model access, quotas, fallback behavior, latency, and cost during authorized implementation.
