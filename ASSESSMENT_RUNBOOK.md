# Financial assessment runbook

Execution requires separate approval for the financial EML and its use with Groq. The commands below are prepared for that run. Holds and partial verdicts remain visible in evaluation.

## Freeze inputs and isolate evaluation

1. Record the approved Git revision, candidate SHA-256, dependency locks, verified model and tool assets, evaluator and nonsecret effective runtime settings. Follow the [independent freeze procedure](evaluation/README.md#freeze-and-release). Keep the supplied EML protected until authorized intake.
2. Have an independent evaluator freeze the authoritative page, field and question populations, including the nine initial questions plus the agreed examination set. Freeze operands, acceptable abstentions, coordinate tolerances and expected dates, signs, scales, currencies, units, header and footnote links. Keep the reference and sentinel under an evaluator-only account or VM, outside runtime mounts, environment, build contexts and working directories.
3. Follow the [restricted Windows synthetic commissioning procedure](evaluation/WINDOWS_RUNTIME_ISOLATION.md). Confirm target runtime read denial and evaluator read success, then verify the sentinel is absent from all seven fresh synthetic exports. The local shared-account configuration does not establish this gate.

## Run the authorized ticket

Reuse the installed environments, staged models and local `.env`. Use one document worker. The operator manages Docker Compose. The dedicated runtime account runs FastAPI and workers. Start ClamAV for intake and confirm scanner readiness. Stop it after intake when there are no other active scans.

~~~powershell
$env:POSTGRES_PORT = '15432'
$env:PADDLE_VL_ENABLED = 'true'
docker compose up -d postgres clamav
.\.venv\Scripts\python.exe -m app.storage.postgres --port 15432
docker compose ps
~~~

In the existing `SINAN\DocIntelRuntime` terminal:

~~~powershell
Set-Location 'D:\email - task'
whoami
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
$env:POSTGRES_PORT = '15432'
$env:PADDLE_VL_ENABLED = 'true'
.\.venv\Scripts\python.exe -B -c "from app.core.config import load_settings; s=load_settings(); print(s.postgres_port, s.paddle_vl_enabled, s.data_dir, s.evidence_dir)"
.\.venv\Scripts\python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
~~~

After PostgreSQL and ClamAV are ready, use a trusted operator terminal with access to the approved original EML and the runtime evidence directory. The operator streams the EML through the authorized API so the runtime account does not need access to the private source directory. Keep the evaluator directory separate.

~~~powershell
Set-Location 'D:\email - task'
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
$out = Join-Path 'D:\DocIntelRuntimeData\evidence' ("assessment-" + [guid]::NewGuid().ToString('N'))
$approvedEml = Read-Host 'Enter the authorized original EML path'
.\.venv\Scripts\python.exe -m scripts.run_document_ticket intake --input $approvedEml --output $out
if ($LASTEXITCODE -ne 0) { throw 'Intake did not pass. Review the saved receipt and stop.' }
$receipt = Get-Content "$out/intake-http-201.json" -Raw | ConvertFrom-Json
if ($receipt.status -ne 'accepted') { throw 'Intake was not accepted.' }
docker compose stop clamav
docker compose --profile graph up -d --no-deps neo4j
# Confirm Neo4j is healthy and RAM headroom is sufficient.
.\.venv\Scripts\python.exe -m scripts.run_document_ticket resume --run-id $receipt.run_id --output $out --allow-cloud
if ($LASTEXITCODE -ne 0) { throw 'A stage failed. Preserve the response and stage receipts before recovery.' }
.\.venv\Scripts\python.exe -m scripts.run_document_ticket readback --run-id $receipt.run_id --output $out
~~~

Resume the same run ID after diagnosing and correcting a recoverable failure. Honor provider rate limits and preserve failures. Compare committed readback with the initial response and retain the revision trail. Record stage durations, worker peaks and AI telemetry. Keep exports private.

## Score offline

Archive evidence under the same private runtime evidence subdirectory. Use the authorized document endpoint with `view=export` for committed analysis, extraction, reconstruction and chunking manifests, and `view=retrieval&verdict_id=<id>` for the recorded retrieval checkpoint. Preserve both the original response and the committed verdict readback. For the ID census, use the scoped readback logic in `scripts/run_synthetic_isolation.py::committed_exports` as a reference for read-only PostgreSQL and Neo4j queries. Do not execute its synthetic CLI on financial input. A missing retrieval checkpoint or mismatched census is a recorded gap. The complete financial evidence-export rehearsal under the approved frozen runtime remains pending.

Give the evaluator a read-only copy of candidate artifacts after the reference freeze. The [reviewer procedure](evaluation/README.md) defines the separate grading populations, matching rules and ledgers.

| Gate | Independent scoring procedure |
|---|---|
| A01 | Compare EML and decoded PDF hashes and byte counts, scanner identity and outcome, and the independently enumerated page census. |
| A02 | Match every frozen span, visual value and cell to page and source coordinates. Check order, relationships, numeric literals, scales and chunk coverage. Count unresolved or unread required fields explicitly. |
| A03 | Compare required persisted and indexed IDs, graph links, hashes and committed readback. Count duplicates and orphans. Confirm searchable chunks and protected evidence after recovery. |
| A04 | Grade each question and material claim, including scope, operands, precision, citations and warranted abstentions. Count unsupported extra claims and reject coordinates without source grounding. |
| A05 | Review controls for scan admission, tampering, failed writes or indexing, repeat delivery, interruption, provider limits and unsupported questions. Require explicit status and evidenced recovery. |

Report matched, missing, mismatched, unread, abstained and extra predictions. Publish exact-field accuracy, precision, recall and F1 with frozen denominators and tolerances, plus per-page errors. The synthetic evaluator covers the synthetic schema. Financial scoring requires the independently authored rubric and frozen population above.
