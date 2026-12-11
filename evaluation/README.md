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
