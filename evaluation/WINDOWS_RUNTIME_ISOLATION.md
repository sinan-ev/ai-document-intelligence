# Commissioning a separate Windows runtime

Use a dedicated standard Windows account for FastAPI, Streamlit and the extraction workers. Keep the evaluator on a separate account. Account provisioning and NTFS changes require operator approval and an elevated administrator. The existing Codex sandbox accounts are managed separately.

| Location or service | Required access for the runtime account |
|---|---|
| Application, worker environments and their base Python installations | Read and execute. Use an accessible installation of the same Python build or grant access only to the necessary base interpreter paths. Avoid grants across the evaluator profile. |
| Approved model files and executables on D: | Read and execute. Give Modify access only to designated runtime caches that actually require writes. |
| Private runtime `.env` | Read, scoped to the named runtime identity. Retain existing owner, SYSTEM and administrator permissions. Avoid granting access to broad groups. |
| Runtime data, manifests, quarantine, evidence and temporary files | Modify, scoped to the runtime account. Use a dedicated runtime data location. |
| Independent reference directory and sentinel | Keep under an evaluator-owned private parent. Remove inherited broad grants there. Grant the evaluator the access needed to score. The runtime identity must receive neither read nor directory-modification rights. |
| PostgreSQL, Neo4j and ClamAV | Use authenticated or configured loopback endpoints. An operator can start Compose under its existing identity. The runtime has no Docker administration requirement. |

Apply only path-specific changes after checking ownership and inherited permissions. A separate account does not create isolation if the reference or its parent still grants access to broad groups. Do not copy grading references into the working tree, application mounts or service configuration.

## Verify under both identities

1. Under the evaluator identity, create the disposable sentinel described in [the reviewer procedure](README.md). Place it under the future reference access policy. Record the approved target runtime and evaluator account identities separately.
2. Under the actual runtime identity, run `.\.venv\Scripts\python.exe -m scripts.check_runtime_identity --sentinel <approved-sentinel-path>`. Use the effective runbook settings and ready services. It checks boot and health, writable storage, staged asset reads, both isolated worker interpreters and service connectivity. It attempts an open of the disposable sentinel without reading content. All access checks must pass and the sentinel open must be denied. The probe requires the existing nonsecret asset inventory in `.cache/assessment-preflight.json`.
3. Execute a synthetic ticket under the same runtime identity. Confirm live scan admission, worker inference, indexing and committed readback. Capture planning and reasoning requests locally without saving auth headers. Keep the captures private. Then run the runtime, evaluator and combined verifier commands in [the reviewer procedure](README.md) against the same sentinel location and those fresh synthetic exports.

The shared operator account can smoke-test the probe and artifact scanner. A passing smoke test still requires separate target-account commissioning before the assessment.

## Run a fresh synthetic commissioning ticket

Keep the existing PostgreSQL and Neo4j services running and start ClamAV if needed. Run Compose commands from the operator session with the PostgreSQL port set to 15432. Wait for the services to report healthy. This procedure uses the same intake and workflow services as FastAPI directly from a synthetic-only CLI.

```powershell
Set-Location 'D:\email - task'
$env:POSTGRES_PORT = '15432'
docker compose up -d --no-build --pull never postgres clamav neo4j
docker compose ps
```

In the restricted runtime session, create an attempt and admit the built-in fixture. The runner adds one unique synthetic header while preserving the original fixture and MIME bytes. Keep the same attempt ID for recovery.

```powershell
Set-Location 'D:\email - task'
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
$env:POSTGRES_PORT = '15432'
$env:PADDLE_VL_ENABLED = 'true'
$attempt = [guid]::NewGuid().ToString('N')
whoami
.\.venv\Scripts\python.exe -B -m scripts.run_synthetic_isolation intake --attempt $attempt
if ($LASTEXITCODE -ne 0) { throw 'Intake failed. Stop and inspect the synthetic receipt.' }
$attempt
```

After intake passes and all scans have finished, the operator can run `docker compose stop clamav`. Leave PostgreSQL and Neo4j available. In the same restricted runtime session continue with the recorded attempt ID. This sends the synthetic prompts to Groq and keeps the actual outbound request bodies private in runtime storage.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.run_synthetic_isolation resume --attempt $attempt --allow-cloud
if ($LASTEXITCODE -ne 0) { throw 'Workflow or export verification failed. Preserve this attempt.' }
```

In the separate evaluator session, paste the printed attempt ID. Use the same disposable sentinel path as the passing formal report. Review the export map and outputs privately.

```powershell
Set-Location 'D:\email - task'
$attempt = Read-Host 'Paste the runtime attempt ID'
$runDir = Join-Path 'D:\DocIntelRuntimeData\isolation-runs' ([guid]$attempt).ToString('N')
$sentinel = 'C:\Users\user\DocIntelEvaluation\synthetic-isolation-sentinel.txt'
$evaluator = Join-Path (Split-Path $sentinel) "synthetic-evaluator-$attempt.json"
$result = .\.venv\Scripts\python.exe -B -m scripts.check_reference_isolation evaluator $sentinel (Join-Path $runDir 'export-map.json')
$exit = $LASTEXITCODE
[System.IO.File]::WriteAllText($evaluator, ($result -join [Environment]::NewLine), [System.Text.UTF8Encoding]::new($false))
if ($exit -ne 0) { throw 'Evaluator isolation check failed.' }
.\.venv\Scripts\python.exe -B -m scripts.check_reference_isolation verify 'D:\DocIntelRuntimeData\runtime-report.json' $evaluator
if ($LASTEXITCODE -ne 0) { throw 'Combined isolation gate failed.' }
```

The combined gate checks identity separation, denied runtime access, evaluator access to the same sentinel path and absence of the sentinel across the seven fresh exports. It does not score verdict accuracy or authorize financial intake.

Use explicit UTF-8 when saving a new formal runtime report under the restricted account. Windows PowerShell redirection can create UTF-16LE. The verifier also accepts existing BOM-marked UTF-16 reports.

```powershell
$sentinel = 'C:\Users\user\DocIntelEvaluation\synthetic-isolation-sentinel.txt'
$report = .\.venv\Scripts\python.exe -B -m scripts.check_runtime_identity --sentinel $sentinel
$exit = $LASTEXITCODE
[System.IO.File]::WriteAllText('D:\DocIntelRuntimeData\runtime-report.json', ($report -join [Environment]::NewLine), [System.Text.UTF8Encoding]::new($false))
if ($exit -ne 0) { throw 'Formal runtime verification failed.' }
```

Score the fresh ticket independently from the evaluator session, with the existing frozen synthetic reference:

```powershell
$receipt = Get-Content -LiteralPath (Join-Path $runDir 'intake.json') -Raw | ConvertFrom-Json
$runId = ([guid]$receipt.run_id).ToString('N')
$admitted = "D:\DocIntelRuntimeData\originals\$runId\original.eml"
.\.venv\Scripts\python.exe -I -B tests/evaluate_synthetic.py tests/references/synthetic_expected.json (Join-Path $runDir 'storage.json') (Join-Path $runDir 'verdict.json') --fresh $attempt tests/fixtures/synthetic/business_review.eml $admitted
if ($LASTEXITCODE -ne 0) { throw 'Independent synthetic scoring failed.' }
```
