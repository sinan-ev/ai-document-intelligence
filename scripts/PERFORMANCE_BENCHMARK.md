# Synthetic performance benchmark

Run these commands only after approval for a live synthetic benchmark and synthetic Groq disclosure. The runner uses existing services and the restricted FastAPI process. It refuses duplicate receipts and validates the prepared synthetic envelope and PDF hash before sending anything. The scorer is offline and receives the independent reference separately.

## Prepare a fresh fixture

From the operator's workspace, choose a fresh UUID once for each attempt. Reusing that UUID reproduces the EML and reference. Changing it produces a fresh EML for comparison without changing the authored PDF population.

```powershell
Set-Location 'D:\email - task'
$attempt = [guid]::NewGuid().ToString()
$inputDir = Join-Path (Get-Location) ".cache\perf-$attempt"
$reference = Join-Path 'C:\Users\user\DocIntelEvaluation' "perf-$attempt"
.\.venv-paddle\Scripts\python.exe -B -m tests.fixture_generators.generate_scale_benchmark --attempt $attempt --input-dir $inputDir --reference-dir $reference
```

The 254-page fixture includes native, raster and rotated pages, tables, charts and footnotes. The private reference records authored text, layout zones, table relationships, visual marks, chronology and expected calculations and abstention. Keep that directory evaluator-only and verify the expected hash before scoring.

## Capture a cold and warm run

Set `$env:DOCINTEL_PERFORMANCE_TRACE = '1'` in the existing restricted API terminal before launching it with the approved runtime settings. Leave the scanner gate, model guard and permissions in place. Use an otherwise idle benchmark window. Record the host state and service readiness in the run notes.

```powershell
$env:DATA_DIR = 'D:\DocIntelRuntimeData'
$out = Join-Path "$env:DATA_DIR\evidence" "perf-cold-$attempt"
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark run --profile cold --input-dir $inputDir --output $out --allow-cloud --pause-after-intake
```

Use `cold` after restarting the API and before any model workload. Windows filesystem cache can remain warm, so record the host state rather than claiming a cold disk cache. For `warm`, prepare a new attempt UUID and input/reference pair, then use `--profile warm` after the cold run without restarting the API. Both labels describe operator setup. A warm fresh run still executes intake and inference. The harness also times three committed readbacks separately.

At the optional pause, an operator can stop only the project ClamAV service after confirming that all scans are idle. Keep PostgreSQL and Neo4j healthy. The runner checks the existing 3,328 MiB prelaunch margin and records operator pause time separately. If it stops after intake, preserve the run ID in `timings.json` and use the existing same-run recovery procedure after authorization.

The private result directory contains measured request times, committed evidence, verdict and retrieval exports. `timings.json` lists new trace filenames under `D:\DocIntelRuntimeData\processed\performance`. Inspect the two summaries for intake and workflow. Counts reflect the observed attempts; stage and worker wall spans are inclusive and must not be summed as end-to-end time. Empty stage metrics indicate no measurement. Embedded batch counts describe scheduled inputs and reranker batches count model forward passes. Process-tree RSS is sampled every 250 ms from the API process and descendants. It excludes Docker services, may count shared pages more than once, and can miss short peaks. Worker and service measurements remain separate.

## Score without the candidate

```powershell
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --reference-dir $reference --run-dir $out --output (Join-Path $reference 'score.json')
```

This pass checks source integrity, exact physical pages, text containment zones and chunk ownership, table and chart structures, chronology, expected calculation results and retrieval status. Review claim completeness, exact operand citations, committed index reconciliation and negative controls separately. Speed alone does not establish acceptance.

## Deferred live PaddleOCR-VL benchmark

- The isolated two-batch live `PaddleOCR-VL` benchmark on `perf/runtime-optimization` was **deferred due to insufficient host RAM**: after temporarily stopping idle `clamav` and `neo4j` containers, host available memory measured `1972 MiB` (below the `3328 MiB` benchmark threshold and the preserved `3072 MiB` `MIN_AVAILABLE_BYTES` admission guard in `app/extraction/visual_vl.py`).
- `PaddleOCR-VL` functionality, checksummed asset verification, and the `3072 MiB` admission guard remain preserved unchanged. Complete the live two-batch `PaddleOCR-VL` benchmark once host RAM headroom meets `>= 3328 MiB` and before full-scale 254-page validation.
