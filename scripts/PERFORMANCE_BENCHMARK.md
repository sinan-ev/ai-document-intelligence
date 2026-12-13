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

## Phase 5 region routing benchmark

The local control compares the previous routing policy with Phase 5 in the same checkout. The previous policy already passed table and image scopes to the reader after decoding a page PNG. The new policy can decode smaller verified PNGs while sending identical pixels and coordinates for those scopes. Both runs use the same preprocessing, checkpoint validation and extractor builds. Each command creates a fresh synthetic EML, requires a clean live ClamAV receipt and publishes the analysis, extraction and measurement JSON under its output directory.

```powershell
.\.venv\Scripts\python.exe -m scripts.region_benchmark .cache/region-baseline baseline
.\.venv\Scripts\python.exe -m scripts.region_benchmark .cache/region-candidate regions
```

| Measure | Previous route | Phase 5 |
|---|---:|---:|
| Physical pages accounted for and extracted | 4/4 | 4/4 |
| Matching evidence, including six table cells | 47/47 | 47/47 |
| Analysis and extraction wall time | 78.67 s | 70.35 s |
| Peak sampled process-tree RSS | 1,466 MiB | 1,507 MiB |
| Peak extractor worker working set | 1,432 MiB | 1,435 MiB |
| Worker image decoding and scoping time | 53.71 ms | 21.91 ms |
| Rotated mixed-page PNG decoded for OCR | 2,621,450 pixels | 301,101 pixels |
| Rotated raster table PNG decoded for PP-StructureV3 | 840,000 pixels | 221,646 pixels |

Both runs produced identical source boxes, polygons, text and table cells. Each recovered six OCR lines from the embedded image and six from the full-page scan, the raster table caption and six cells including `-24.50`, and the chart footnote and grounded April 93, May 113 and June 103 mark relationships. The control included 90° and 270° PDF rotations. The chart resolved through the existing native proof. A focused test exercised the full-page visual retry with simulated model output.

This sequential pair ran 8.32 s faster with a 41 MiB higher sampled RSS peak. Wall time includes preprocessing, artifact checks and worker startup and excludes intake and scanning. Process-tree RSS was sampled every 250 ms and excludes Docker services. These measurements represent one baseline-first pair. The retained receipts are under `.cache/phase5-baseline-final` and `.cache/phase5-regions-final`. PaddleOCR-VL live multi-batch inference remains deferred with the 3,072 MiB admission guard and 3,328 MiB benchmark threshold.

## Phase 6 BGE-M3 benchmark

Run `.\.venv\Scripts\python.exe -m scripts.embedding_benchmark` from the checkout. The harness compares the worker at `cb88663` with the current worker in separate offline CPU processes using the same pinned weights. The 28 authored inputs comprise eight distinct texts and 20 repeats. Four queries rank four authored topics by cosine similarity.

| Measure | Baseline | Phase 6 |
|---|---:|---:|
| Worker wall time including startup and verification | 48.48 s | 47.29 s |
| Inference time | 6.78 s | 2.07 s |
| Model initializations | 1 | 1 |
| Inference batches reported | 14 | 2 |
| Peak sampled process-tree RSS | 2,292 MiB | 2,299 MiB |
| Peak worker working set | 2,234 MiB | 2,237 MiB |
| Correct top-ranked topics | 4/4 | 4/4 |

All rankings matched. Across 28 normalized 1,024-dimensional vectors the maximum absolute coordinate difference was 7.45e-8, within the 1e-5 allowance for FP32 rounding across batch layouts. Peak RAM was slightly higher in this baseline-first pair. The duplicate-heavy workload measures the benefit of exact deduplication alongside removal of the discarded probe forward and memory-aware batching. The worker releases the single resident model when the request ends.

## Phase 7 BGE reranking benchmark

Run `.\.venv\Scripts\python.exe -m scripts.reranking_benchmark`. The harness sends identical authored inputs to the worker at `bce415f` and the current worker in separate offline CPU processes. Four query groups contain 48 candidate pairs, including 12 exact repeats. Recall and linear-gain nDCG use K=3. MRR uses the full ranking.

| Measure | Baseline | Phase 7 |
|---|---:|---:|
| End-to-end reranker wall time | 53.85 s | 42.57 s |
| Worker time including model initialization | 37.00 s | 24.70 s |
| Inference time | 20.47 s | 9.23 s |
| Model initializations | 1 | 1 |
| Forward passes | 48 | 5 |
| Peak sampled process-tree RSS | 2,986 MiB | 2,998 MiB |
| Peak worker working set | 2,859 MiB | 2,853 MiB |
| Recall@3 / MRR / nDCG@3 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

All 48 scores were mapped back to their original candidates. Every ranking matched, and the maximum absolute logit difference was 1.97e-6. This baseline-first pair met the 45-second wall-time target for the authored workload. The earlier four-pair batch cap trial took 48.42 s wall time. The final cap is eight with token budgets based on available RAM and smaller-batch retries on allocation failure. Peak process-tree RAM rose by 12 MiB in the final pair. Model initialization remains once per offline request, and the worker releases the model before the next model stage.

## Phase 8 retrieval I/O benchmark

Run `.\.venv\Scripts\python.exe -m scripts.retrieval_io_benchmark` with the existing local PostgreSQL and Neo4j services. The harness compares `7d416ff` with the current route on the same authored revision. The workload uses 192 chunks and 12 tasks, including eight repeated searches. Fixed synthetic vectors isolate PostgreSQL, pgvector, lexical and exact-value search, Neo4j reconciliation, evidence serialization, and checkpoint publication and readback. The harness also checks revision isolation with overlapping IDs and refuses a synthetic index marked complete with missing vectors.

| Measure | Baseline | Phase 8 |
|---|---:|---:|
| Wall time | 2.475 s | 0.571 s |
| PostgreSQL statements | 39 | 5 |
| Neo4j traversal queries | 12 | 1 |
| Checkpoint readback file reads | 50 | 6 |
| Checkpoint readback bytes | 6,963,138 | 897,870 |
| Peak sampled process RSS | 198 MiB | 175 MiB |
| Correct top-ranked chunks | 12/12 | 12/12 |

Every returned ranking, evidence row, provenance link and protected set matched. The timing includes the retrieval completeness check, checkpoint publication and a verified readback. Disk figures count application file reads and logical bytes, including checksum sidecars. Peak RAM excludes PostgreSQL and Neo4j. This was a single baseline-first paired run.

## Phase 9 bounded artifact verification

Run `.\.venv\Scripts\python.exe -m scripts.parallel_verification_benchmark`. The control warms a fixed set of 56 authored PNGs, then alternates three sequential and three controlled trials using the same 176,446,119 bytes and expected SHA-256 values. Each trial verifies every artifact exactly once. Wall time and CPU use are medians. Peak RAM is the highest sampled system usage across all trials in each mode.

| Measure | Sequential | Controlled |
|---|---:|---:|
| Verification wall time | 0.513 s | 0.289 s |
| Process CPU use, with one core at 100% | 94.8% | 167.0% |
| System CPU use | 50.6% | 61.6% |
| Peak system RAM in use | 12,979 MiB | 12,990 MiB |
| Artifacts verified per trial | 56/56 | 56/56 |

The low-memory control reported one byte below the 1,536 MiB admission floor. It verified 56/56 artifacts in 0.514 s with zero parallel waves. These timings measure artifact verification in a warm filesystem cache. System CPU and RAM include concurrent services.

The PDF worker must finish rendering before a fresh analysis verifies its generated files. At that point the orchestrator still holds the cross-process worker slot. Verification can admit at most two readers for a manifest of at least 4 MiB, on two available CPU cores and with at least 1,536 MiB host headroom. It rechecks admission before each pair and drains the current pair before falling back to sequential reads. Cache hit verification, malware scanning, inference, and publication retain their existing execution order.

## Offline 254-page synthetic benchmark

Use the existing fixture generator to create two attempts with identical PDF bytes and separate synthetic reference directories. The local runner uses a fresh ignored runtime root per attempt, requires live ClamAV and enables PaddleOCR-VL. It calls production document preparation, durable storage, BGE indexing, Neo4j projection, hybrid retrieval, reranking, and the deterministic finding verifier. Authored planning and proposal controls execute only in the benchmark process. The runner clears the Groq key, and it publishes benchmark evidence without committing a production verdict. The production cloud-authorization requirement remains in effect.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.offline_scale_benchmark cold <cold-input-dir> .cache/phase11-cold
.\.venv\Scripts\python.exe -B -m scripts.offline_scale_benchmark warm <warm-input-dir> .cache/phase11-warm
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --reference-dir <synthetic-reference-dir> --run-dir .cache/phase11-cold --output <synthetic-score-file>
```

The scorer runs separately and receives the generated synthetic reference. The runner receives only the authored EML and identity manifest. Local timings include the authored controls and exclude provider inference, independent scoring and database migration. The warm attempt uses a fresh Python process and distinct source and evidence identities against the warmed host and database. It performs full processing again. Committed evidence readback is timed separately in each run.

If the full-population offline reasoning control abstains on the authored request for the summary exhibit, replay that explicit scope separately. The replay verifies only the two calculation tasks on the retrieved summary exhibit and retains the original whole-document decision result. It writes a separate benchmark-only verdict. It never changes published retrieval, the original control result, or fresh-run timings.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.offline_scale_benchmark replay-summary .cache/phase11-cold
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --summary-replay --reference-dir <synthetic-reference-dir> --run-dir .cache/phase11-cold --output <summary-score-file>
```

### Measured Phase 11 results

| Local wall-clock component | Cold | Warm |
|---|---:|---:|
| Intake with live ClamAV | 16.91 s | 0.66 s |
| Prepare document through chunking | 628.44 s | 609.61 s |
| Commit and read back storage | 75.85 s | 11.48 s |
| Vector indexing | 219.22 s | 194.60 s |
| Neo4j projection and reconciliation | 10.52 s | 9.48 s |
| Offline planning control | 0.61 s | 0.55 s |
| Retrieval, reranking and checkpoint readback | 110.76 s | 101.25 s |
| Offline verification control | 2.61 s | 2.86 s |
| Additional committed evidence readback | 5.71 s | 5.67 s |
| **Fresh local run with offline controls** | **17 min 56.29 s** | **15 min 42.15 s** |
| Peak sampled process-tree RSS | 3,142 MiB | 3,140 MiB |

Both runs matched 2,243/2,243 independently specified fields with verified chunk ownership. They accounted for 254/254 pages, 52/52 tables, 51/51 chart structures, 360/360 lexical entries and vectors, and 8,375 Neo4j nodes plus 11,860 edges. Each run reported zero failed extraction attempts, reconstruction gaps, source exceptions and chunking failures. The 203 native and 51 raster pages went through normal routing. Verified native proofs satisfied 103 table and chart jobs. Each run initialized its analysis worker, PyMuPDF worker, PaddleOCR model, chunk tokenizer and reranker once. BGE-M3 initialized once for indexing and once for queries.

The main bottlenecks were PaddleOCR inference at 505.06 s cold and 525.77 s warm, BGE-M3 indexing inference at 168.16 s and 155.95 s, and retrieval at 110.76 s and 101.25 s inclusive. Extraction receipts took 555.63 s cold and 582.36 s warm, inclusive of analysis. The chunk worker took 68.98 s and 22.44 s. Nested worker spans overlap the wall-clock rows above. The fresh local runs exceeded the 15-minute ceiling by 176.29 s cold and 42.15 s warm. Provider latency and autonomous provider answer quality were outside these measurements.

Original retrieval Recall@16 was 1.00 cold and 0.67 warm over three authored tasks. Summary-evidence ranks were 2/1/2 cold and 20/1/2 warm. The explicit summary-scope verification replays independently passed all four answer checks in 1.29 s cold and 1.18 s warm. Full-population calculation abstentions remain in the original artifacts, and the decision abstention was verified over the complete retrieval output.

A separate retrieval replay added the authored Exhibit 001 and WS-0001 locators to the two tasks whose original email requests the summary exhibit. The original runs and their timings were preserved. The replay took 106.47 s cold and 116.75 s warm against the committed indexes. Both scored Recall@16 of 1.00 with summary-evidence ranks 1/1/2.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.offline_scale_benchmark replay-retrieval .cache/phase11-warm
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --retrieval-replay --summary-replay --reference-dir <synthetic-reference-dir> --run-dir .cache/phase11-warm --output <control-score-file>
```

Recorded benchmark output directories are `.cache/phase11-live-vl`, `.cache/phase11-offline-cold`, and `.cache/phase11-offline-warm`. The independent scores and generated references remain outside the candidate runtime directories.

### Phase 11 corrective controls

- Grouped vector charts now require a consistent baseline and scale, a complete repeated color sequence, uniquely matched legend swatches, and a printed value for each mark. Directed box diagrams require an observed shaft, arrowhead and uniquely identified endpoints. The worker binds verified geometry to the original text readings. The scan-cleared control recovered all six chart values, both series and both arrows. Reconstruction preserved six series links and two directed links. Unsupported visual candidates still require the existing cross-validation and fallback routes.
- Autonomous retrieval resolves explicit summary references against committed headings. It accepts a unique summary heading or the opening title of a consistently numbered exhibit series. Relevant chunks linked to that page receive reserved reranker slots. The existing candidates and exact evidence stay available, and decision tasks retain whole-document retrieval.
- On three verified raster inputs, two-thread PaddleOCR took 31.79 s and four-thread PaddleOCR took 39.48 s. The whitespace crop trial took 35.46 s. The installed oneDNN path raised an unsupported PIR attribute error, and the reduced detector resolution changed recognized text. Raster OCR retains its original configuration.
- On 32 stored chunks, two-thread BGE-M3 with batches of four took 20.14 s of inference. Four threads with batches of eight took 14.33 s, with a maximum vector-coordinate difference of 1.49e-7 and a 16 MiB rise in peak worker working set. The four-thread bulk route checks CPU affinity and host headroom. Smaller requests retain the previous thread cap.
- Verified storage replays with 410 existing blobs took 7.50–9.01 s before the change and 4.40–4.54 s with batched reads and digest-addressed reuse. Each replay reconciled the same revision, records, links, chunks and original bytes.

The fresh corrective cold attempt passed live scanning, then extracted 254/254 pages and independently matched and chunk-covered 2,243/2,243 fields, including 52 tables and 51 charts. PostgreSQL reconciled all 360 chunks and vectors. Neo4j reconciled 8,375 nodes and 11,860 edges. The reranker timed out during a host interruption and left a Windows staging-directory lock. The timeout path now terminates worker descendants before cleanup. A real subprocess regression verified that the child exited and the directory could be removed.

The completed cold stages took 812.18 s through chunking, 8.38 s for storage, 277.64 s for vector indexing and 9.15 s for graph reconciliation. Raster OCR inference accounted for 725.35 s. The host interruption makes the full attempted wall time unusable for the throughput target. Recovery used the committed index, executed normal retrieval with the source-grounded locator, and independently scored Recall@16 of 1.00 with ranks 1/3/2 and all four scoped answer checks passing. Recovery elapsed time is tracked separately. The warm attempt was canceled at the operator's request after intake and yields no comparable timing. A fresh complete run below 15 minutes remains unverified.

Recovery and extraction-only scoring can be run independently of fresh timing.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --coverage-only --reference-dir <synthetic-reference-dir> --run-dir .cache/phase11-corrective-cold --output <coverage-score-file>
.\.venv\Scripts\python.exe -B -m scripts.offline_scale_benchmark recover-retrieval .cache/phase11-corrective-cold
.\.venv\Scripts\python.exe -B -m scripts.performance_benchmark score --summary-replay --reference-dir <synthetic-reference-dir> --run-dir .cache/phase11-corrective-cold/recovery --output <recovery-score-file>
```

### Phase 11 regression diagnosis

| Saved trace comparison | Prior run | Corrective attempt |
|---|---:|---:|
| Raster OCR inputs | 51 | 51 |
| PaddleOCR initializations / recycles | 1 / 0 | 1 / 0 |
| PaddleOCR batches | 5 | 6 |
| PaddleOCR initialization | 20.38 s | 18.82 s |
| PaddleOCR inference | 525.77 s | 725.35 s |
| Vector inputs / total model tokens | 360 / 18,400 | 360 / 18,400 |
| BGE-M3 batches / allocation retries | 90 / 0 | 45 / 0 |
| BGE-M3 initialization | 5.10 s | 4.13 s |
| BGE-M3 inference | 168.16 s | 242.19 s |
| Vector index wall time | 219.22 s | 277.64 s |

All raster input hashes and statuses matched. The native census again accounted for 203 jobs and avoided 103 redundant vision or structure jobs. All embedding bodies and token counts matched as a multiset. The extra OCR batch is consistent with the adaptive deadline shrinking batches after slower jobs. Initialization, recycling, additional extraction work and allocation retries explain neither regression. Saved traces lack contemporaneous CPU occupancy and hard-page-read counters, so they cannot quantify historical paging or contention.

Windows Power-Troubleshooter recorded standby between 03:30:04 and 07:29:58 IST. Kernel-General recorded a 14,377.900 s hardware-clock correction on wake, accounting for nearly all of the timed-out worker's 14,401.054 s span. A bounded reconstruction of all 50 reranker pairs finished in 105.40 s wall time, including 51.56 s of inference and no allocation retries. The 900 s timeout and process-tree cleanup remain in force.

A guarded three-page OCR control reproduced all source text with 45.88 s inference wall time, 69.41 process CPU seconds and 31.54 s initialization. The host averaged 47.6% CPU with at least 3,160 MiB available during that probe. Eight host-wide counter samples observed 478 page reads/s on average during the probe. Those counters include other processes and file-backed pages. They cannot attribute paging to the model or explain the original slowdown.

On 32 identical chunks, the two-thread/four-item control took 25.71 s inference wall time and 38.50 process CPU seconds. The four-thread/eight-item trial matched vectors within 1.49e-7 and recorded 14.39 s of inference, 53.75 process CPU seconds and a 157.17 s sampling gap. That gap invalidates the elapsed trial comparison. The default returns to two threads and batches of four. Explicit bulk configuration can still use four threads with the existing affinity and RAM checks.

Traces now retain host RAM and swap usage, host CPU samples, worker inference CPU time, OCR batch populations and maximum sampling gaps. A gap of at least ten seconds marks the timing as interrupted, including in offline benchmark timing receipts. Accuracy and completeness scoring remain available for any completed evidence.

The bounded retrieval parity control can be run with `.\.venv\Scripts\python.exe -B -m scripts.retrieval_scope_control`. It creates two fresh, four-chunk PostgreSQL revisions with distinct IDs, fixed query vectors and live Neo4j and BGE reranking. Both ranked the requested summary first, reranked 4/4 candidates, and retained both exact-value matches. Reranker model time was 56.25 s and 22.23 s respectively. Both traces recorded uninterrupted timing. No full-scale rerun was started.

### Final fresh Phase 11 run

On 13 December 2026, a new 254-page synthetic delivery passed live ClamAV and ran from intake to committed evidence readback with offline planning and proposal controls. Available RAM before launch was 3,656 MiB. The trace accepted 1,397.70 s (23:17.70) with a maximum sampling gap of 1.27 s. The run exceeded the 15-minute target by 497.70 s. Independent scoring took 1.22 s afterward. Production cloud latency and provider output quality were outside this measurement.

| Sequential runner step | Seconds |
|---|---:|
| Intake and scanning | 1.08 |
| Document preparation | 798.97 |
| PostgreSQL storage | 12.70 |
| Vector index | 463.20 |
| Neo4j projection | 9.81 |
| Offline planning control | 0.68 |
| Retrieval | 98.10 |
| Offline verification control | 2.76 |
| Scoped verification | 0.01 |
| Committed evidence readback | 3.14 |

Within preparation, analysis took 25.13 s, extraction 737.21 s, reconstruction 0.40 s and chunk partitioning 9.27 s (51.39 s including chunk worker lifecycle). PaddleOCR inference consumed 665.82 s across 51 pages and five batches, with one initialization (23.85 s) and no recycling. There were 203 native jobs and no PaddleOCR-VL calls in this fixture. BGE-M3 index inference consumed 385.15 s in 90 batches at two threads, with one initialization (11.71 s), 360 fresh embeddings and zero allocation retries. Retrieval initialized BGE-M3 once more (4.17 s) and BGE reranking once (14.60 s). Reranking completed all 52 pairs in seven batches with zero retries, 23.14 s of inference and 37.77 s of model time. OCR and index inference alone totaled 1,050.96 s.

Peak sampled process-tree RSS was 3,137 MiB, minimum available host RAM 349 MiB and peak reported host swap use 743 MiB. The trace averaged 49.1% host CPU. The separate Windows typeperf sampler collected 1,369 valid samples across launch and shutdown, averaging 47.9% CPU (88.5% peak), 89.9 page reads/s (2,289.3 peak) and 2,167.0 pages input/s (244,370.2 peak). These are host-wide rates that include file-backed paging and unrelated processes.

Independent scoring verified 254/254 extracted pages, 2,243/2,243 matched and chunk-covered fields, 52/52 table structures, 51/51 chart structures and 4/4 scoped answer checks. Fresh retrieval achieved Recall@16 of 1.00 on three controls at ranks 1, 3 and 2. Readback reconciled 360/360 chunks, vectors and lexical entries, plus 8,375 nodes and 11,860 edges. It reported zero source exceptions, chunk failures or unresolved reconstruction records. A separate fresh, scan-cleared native geometry control verified all six grouped-chart values across Actual and Plan and both directed diagram edges by their exact endpoints. Model-only visual extraction remains subject to the limitations recorded above.

Use a fresh attempt ID and output directory with the existing offline runner and score from the separately generated synthetic reference directory. Sample host paging and CPU with Windows typeperf counters Memory\Page Reads/sec, Memory\Pages Input/sec and Processor(_Total)\% Processor Time at one-second intervals. Accept elapsed time only when timing_interrupted is explicitly false. The scoped verdict was generated inside the fresh runner. The scorer's historical --summary-replay flag selects that persisted verdict.
