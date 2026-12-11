# Independent financial grading preparation

Use [financial-reference.schema.json](financial-reference.schema.json) under the evaluator identity. The schema contains structure and validation constraints. It contains no financial answers.

For Windows, use the [runtime commissioning procedure](WINDOWS_RUNTIME_ISOLATION.md) to provision and test the runtime boundary before scoring.

## Reviewer inputs

- Identify the EML and decoded attachments using independently computed hashes and sizes. Establish the physical page count, order and orientation from the original document. Identify the authoritative source for each question and material claim.
- Freeze the nine initial questions and the agreed additional examination set, including any unseen cases supplied by the reviewer. Derive expected claims, exact literals, signed Decimal values, currencies, units, scales, dates, entity scope and ordered operands directly from the original source. Identify unsupported questions and explain each warranted abstention.
- Supply page and field IDs, reading order, table, header, footnote and visual relationships, and bounding boxes in top-left PDF source points on the unrotated page. Freeze text normalization, coordinate tolerances and calculation tolerances before seeing candidate output.
- Record the reviewer, freeze date, rubric ID, approved candidate tree hash and SHA-256 of each completed private reference. Keep the reference bytes exclusive to the evaluator role under an evaluator-only account or VM. Give the run operator only the reviewer's attestation, the hash, population counts and release status.

## Validate and score privately

1. Validate the frozen reference with a Draft 2020-12 JSON Schema validator with format checking. Independently check that attachment, field, question and claim IDs are unique, all references resolve, page sequences match the source census, and coordinate boxes are ordered and within the page. Check that each ordered operand list and every required field belongs to the correct source and scope. A schema pass establishes structure.
2. Before the run, commission reference isolation using a disposable file named `synthetic-isolation-sentinel.txt` in the same evaluator-protected location and under the same access policy as the future reference. Its contents should be `ASSESSMENT_TEST_SENTINEL_` followed by 64 random lowercase hexadecimal characters. Do not send the marker or any actual grading reference to runtime.
3. Under the target runtime Windows identity, run `python -m scripts.check_reference_isolation runtime <sentinel-path>`. Preserve the report. It must record an actual permission denial. A missing file cannot substitute for denial. Under the distinct evaluator identity, run `python -m scripts.check_reference_isolation evaluator <sentinel-path> <export-map.json>`. The private map supplies distinct synthetic storage, chunks, index, retrieval, planning-request, reasoning-request and verdict exports. Then run `python -m scripts.check_reference_isolation verify <runtime-report.json> <evaluator-report.json>`. If using a VM, additionally preserve the evaluator-only mount configuration and obtain a denial under the target identity on the agreed controlled path. A shared-account smoke test cannot satisfy the gate.
4. Apply the A01–A05 procedure in [ASSESSMENT_RUNBOOK.md](../ASSESSMENT_RUNBOOK.md) to private candidate exports. Grade independently at field, page, question and claim level. Retain denominators, true and false positives, omissions, abstentions, errors and precision, recall and F1. Include a per-gate decision and the evidence supporting any failure.

Use exact decimal comparison within the frozen tolerance and record whether a material claim was reported directly or derived from verified operands. Keep the candidate and evaluator artifacts separate throughout scoring.

## Reviewer workflow and grading populations

1. Under the evaluator identity, work from an independently authorized copy of the original EML. Record its byte count and SHA-256, decode MIME without altering the attachment bytes, and record the PDF byte count and hash. Independently enumerate physical pages with a trusted offline viewer. Apply the approved safety procedure before rendering. Keep the source copies, notes and reference out of the candidate workspace.
2. Inspect every physical page at a readable zoom. Record page dimensions, orientation, and a reviewed-readable, confirmed-blank or confirmed-unreadable disposition. A blank or unreadable page requires a rationale and still counts in A01. Any unresolved readability dispute blocks a claim of complete extraction. List every required text span, table cell, header, caption, footnote, label, value, legend and visual relationship. Record reading order, row and column headers, continued tables, units, periods and footnotes as typed relationships. Use stable reviewer IDs. The field inventory, rather than the candidate's chosen chunk count, defines the chunk-coverage denominator.
3. Reconstruct email chronology independently. Transcribe the nine applicable initial questions from the original email and freeze the additional question population before seeing candidate output. For a new unseen ticket, preserve its own source identity, frozen question set and matching rubric in a separate private evaluation record. For each question, record its expected disposition, material claims and exact source locations. Independently calculate results from ordered source operands using Decimal or an audited worksheet. Record scale, unit, currency, sign, reporting period, scope and allowed tolerance. For absence claims, document the evidence searched and why abstention is warranted. Candidate answers, retrieval output and model confidence are excluded from reference authoring.
4. Have a second independent reader reconcile the page census and check each field, claim, citation and calculation against the source before the freeze. Resolve discrepancies before opening candidate outputs. Structural validation catches internal inconsistencies. It cannot establish independent truth or detect a readable field the reviewers both missed.

## Matching and score ledgers

- **Physical pages:** match by independently decoded attachment SHA-256 and one-based physical page. Score order, orientation and the page census. Document labels are descriptive and never replace the physical index. Record table grid rows and columns as one-based positions, with merged spans. Normalize candidate grid indices before comparison.
- **Text and evidence:** normalize Unicode NFC and whitespace with the frozen rule. Preserve punctuation, case, digits, signs, and units when material. Match on the correct original source and page, and require the correct field or region. Compare box edges against the frozen tolerance. A narrower native text outline may match a larger frozen cell only when it is within tolerance of that cell's bounds or contained in it, and the exact literal and header relationships independently identify that cell. Reject whole-page highlights as exact citations. Use top-left unrotated PDF source points. Email offsets are zero-based, end-exclusive Unicode character offsets in the independently decoded MIME part with CRLF and CR normalized to LF. Preserve MIME part and chronological message identity.
- **Numbers and calculations:** match reported sign, literal precision, scope, period, unit and scale. Compare reported Decimal values exactly after restoring scale. Compare derived values only within their frozen tolerance and only when the operation and ordered source operands match. A matching final number with wrong operands is incorrect.
- **Field ledger:** one entry per frozen field with reference ID, candidate source ID, page, text or value verdict, coordinates verdict, relationship verdict, chunk IDs, covered fragment offsets, and reason. Track ownership exactly once. Context-only references do not establish owned content. Preserve heading, table/footnote links and page continuations. An explicit chunk failure has visibility and remains a coverage failure. Add a separate row for each unmatched candidate prediction. Never award repeated copies of one matched field.
- **Question and claim ledger:** record question ID, disposition, claim ID, candidate claim or abstention, match status, calculation and citation evidence and reason. An answer question passes only when all required material claims pass and it adds no unsupported claim. A required abstention passes only with the warranted limitation and no invented answer. Unmatched candidate claims are false positives. Preserve counts separately for initial and additional questions.
- **Metrics:** report exact-field accuracy and recall as matched required fields divided by the entire frozen required field population. Report precision as matched predictions divided by all predictions and F1 as the harmonic mean. Missing, incorrect, unread and inappropriately abstained fields remain in the denominator. Report counts and mark a zero-denominator metric unavailable. Keep per-page errors and the final A01–A05 results. All mandatory gates must pass.

For A03 compare the exact committed unit and chunk IDs, revision, parent links, body hashes, eligible vector and lexical IDs, and graph evidence IDs against the field ledger. Require readback and a post-restart retrieval proof. For A05 use separate authorized synthetic controls for scan failure/limits, missing or corrupt pages, failed writes or indexing, repeated delivery, restart and unsupported requests. For each control record stimulus, expected status, observed status, artifacts and recovery, including an explicit failure for a missing control. Keep these controls distinct from financial accuracy denominators.

## Freeze and release

1. On the operator side, audit and obtain approval for the exact candidate changes before committing. Fingerprint the clean committed checkout and rehash the 58 commissioned model/tool files using the existing inventory. Use the same checkout and effective settings at run time. The fingerprint is a SHA-256 of the canonical sorted JSON map of Git-visible file paths to SHA-256 byte hashes. Keep Git HEAD, source fingerprint, asset inventory, dependency locks, Python versions, provider model, scanner signatures and nonsecret runtime settings with the run record.

   ```powershell
   git status --short
   git diff --check
   .\.venv\Scripts\python.exe -B -m scripts.candidate_fingerprint --require-clean --expected-assets .cache/assessment-preflight.json
   ```

   Save the resulting manifest privately. A draft fingerprint without `--require-clean` can help review changes and cannot authorize execution. Reattest after any candidate, rubric, dependency or asset change.

2. Under the evaluator identity, validate and hash the exact private reference bytes. Use schema version 2 and the approved candidate SHA-256 from step 1. The expected page count is a check on the independent census, not a value to fill in without inspecting the source.

   ```powershell
   $reference = 'C:\Users\user\DocIntelEvaluation\financial-reference.json'
   $candidateTree = Read-Host 'Approved candidate SHA-256'
   .\.venv\Scripts\python.exe -I -B evaluation/validate_reference.py $reference --candidate-tree-sha256 $candidateTree --expected-pdf-pages 254
   if ($LASTEXITCODE -ne 0) { throw 'Private reference did not pass validation.' }
   Get-FileHash -LiteralPath $reference -Algorithm SHA256
   ```

3. Seal the reference, matching rules, additional question inventory, and reviewer sign-off together. Hash any separate rubric or worksheet files individually. Preserve the exact sealed bytes and an independently stored hash attestation. Rehash before scoring. Share only approved candidate identity, reference and rubric hashes, population counts and release status with the operator. Reference answers and detailed scoring ledgers stay evaluator-only. Any correction creates a separately hashed version with an explicit change record.
4. Reconfirm the runtime isolation gate on the intended freeze and obtain separate approval for financial execution and Groq use. Release only after all preflight gates pass. Export candidate receipts and answers into runtime evidence storage under the runbook, then transfer a read-only copy to the evaluator for scoring.

Both verifier commands require the exact basename `synthetic-isolation-sentinel.txt`. If the disposable file was given another name, rename it in place under the evaluator identity and use that same path in both reports. Preserve its ACL and verify the marker format privately. The filename check runs before the runtime access probe and cannot establish an NTFS denial.
