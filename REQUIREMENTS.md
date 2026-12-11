# Requirements and acceptance conditions

Prakash's latest directions and the original hiring-assessment brief both apply. The original source conditions are mapped below. The financial EML is registered, and its message and attachment contents await the approved assessment run.

| Area | Acceptance condition |
|---|---|
| Autonomous workflow | An original EML triggers conversation reconstruction, attachment discovery, business task identification, evidence retrieval, calculations where applicable, and a consolidated verdict without requiring user questions. The same implementation handles an unseen ticket. |
| Secure intake | Preserve original EML and attachment bytes with SHA-256. Validate types and require a successful malware scan before document processing. Hold or quarantine dangerous and unscannable files. Document content cannot override security controls. |
| Adaptive extraction | Account for all physical PDF pages. Pick tools by page or region. Recheck incomplete, conflicting, or uncertain content selectively. Retain readable information, original values, layout, table relationships, footnotes, and exact source coordinates. Record failures explicitly. |
| Semantic chunking | Reuse Docling HybridChunker where appropriate. Validate coverage and embedding token limits. Preserve large tables, merged headers, long sections, parent-table links, and source references across chunks. |
| Durable knowledge | Use reusable schemas and stable IDs, transactions, revisions, idempotency, and restart recovery. Reconcile documents, findings, chunks, embeddings, and graph records. Detect duplicate counting and missing records. |
| Graph reasoning | Compare PostgreSQL, pgvector, and relational retrieval with the addition of Neo4j. Measure the difference and maintain consistent entities, edges, source references, and revisions. Require evidence for each edge. |
| Retrieval and reranking | Compare retrieval and answer quality with and without BGE Reranker v2 M3. Retain exact matches, financial values, identifiers, table headers, footnotes, and contradictory evidence even when ranking scores are low. |
| Calculations | Infer operation and operands from each case. Execute only approved reusable operations. Preserve source operands, reporting periods, entities, scope, currencies, units, signs, and precision. Validate selections and results deterministically. |
| Verification | Bound and justify further AI passes. Prefer deterministic checks and retain established findings unless new evidence supports a revision. Each verdict must cite its evidence and communicate unresolved contradictions or gaps. |
| Model access and cost | Test GPT-OSS 120B through Groq against authorized inputs. Verify availability, quota, latency, usage, and fallback. Record all AI calls, tokens, timing, and costs or mark costs unavailable when they cannot be confirmed. |
| Independent evaluation | Define synthetic expectations independently before implementation. Keep reference answers outside the runtime pipeline. Run extraction, retrieval, evidence, calculation, and failure tests. Freeze the implementation before unseen-ticket examination. |
| Reproducibility | Deliver runnable code, setup instructions, actual extraction and retrieval results, evidence-backed answers, performance measurements, failure tests, and known limitations. |

The financial ticket must not drive hard-coded answers, business-specific schemas, formulas for the nine assessment questions, file names, or page selections. Runtime evaluation criteria and prompts stay unchanged for independent examination. The accuracy target applies to the finite assessment rather than all future cases.

## Original assessment reconciliation

The three-page candidate brief, v1.0, is titled *Email-to-answer intelligence challenge*. Its test input matches the name of the registered financial EML. The original is recorded in [PROGRESS.md](PROGRESS.md). The following conditions retain the brief's R01–R07 and A01–A05 identifiers for traceability.

### Assignment and functional requirements

The isolated subsystem must execute a connected run from original email acquisition through MIME attachment recovery, malware scanning, complete visual and native extraction as applicable, semantic reconstruction and chunking, durable storage, indexing, retrieval, source-grounded answers, verification, and readback. Demonstrate the connected execution itself. The synthetic-first milestone remains required before the supplied run.

The brief describes a three-message financial thread with an earlier instruction corrected by the latest message. It identifies the embedded `Financial.pdf` as the unchanged HM Treasury Annual Report and Accounts for the year ended 31 March 2025. It states 254 physical pages, no native extractable text detected, and dense tables, charts, figures, rotated pages, narrative, and footnotes. These are source-brief expectations. The unopened attachment's properties must be established independently during the assessment run. The nine questions are the initial examination set within a larger independently graded population.

| ID | Mandatory condition | Prakash alignment and retained scope |
|---|---|---|
| R01 | Accept the complete original email through controlled mailbox or authorized EML intake. Preserve subject, sender, recipients, dates, message ID, quoted history and attachment linkage. Recover actual PDF bytes from MIME and record original EML and decoded attachment hashes. A detached upload or remote link does not satisfy recovery. | Autonomous workflow and secure intake. Authorized EML is valid for the demonstration. Live mailbox connectivity requires separate evidence. Derive the latest applicable scope from chronology. |
| R02 | Use a working malware scanner before parsing or indexing. Record scanner identity and version, attachment hash, outcome, errors and limits. Reject or quarantine unsafe, incomplete or unscannable files. Show a clean control and a safe simulated refusal without live malware. | Secure intake. The selected scanner remains ClamAV/FreshClam. A failed or inconclusive scan never admits the attachment. |
| R03 | Enumerate physical pages independently. Extract all required readable narrative, tables, image text, charts, captions, headers, footnotes and relevant visual relationships. Preserve raw readings, source regions, uncertainty, rotations, columns, merged cells, signs, year comparisons and unit scales. | Adaptive extraction remains selective by region while coverage applies to all pages and required content. A summary does not fulfill extraction. |
| R04 | Chunk by document structure. Preserve table row, column and header associations, heading hierarchy, cross-page continuity, context, email chronology and provenance. Map every required extracted unit to a durable chunk or an explicit failure. Prevent overlap from counting facts twice. | Keep Docling HybridChunker where appropriate, with coverage and token-limit checks and parent-table links. |
| R05 | Store original email and PDF bytes, extracted units, chunks and metadata with stable source, document, page and revision IDs. Verify committed rows and original-byte readback. Keep precision, units and references. Retry without duplicate logical records. | Durable knowledge retains transactional writes, restart recovery, and reconciliation. A success message alone does not prove a commit. |
| R06 | Index every eligible persisted chunk with source identity and retrieval metadata. Reconcile persisted and indexed ID populations. Retrieve semantic evidence and preserve exact numeric and table lookup. Prove retrieval after a process restart. | Keep pgvector, full-text and relational retrieval, the Neo4j comparison, and the reranking evaluation. Preserve exact matches and contradictory evidence. |
| R07 | Answer all nine initial questions from the persisted index. Cite original email or PDF page and exact visual, table or text region for material claims. Distinguish reported from calculated values. Validate calculation, period, entity, scope, sign and units. Show retrieved evidence, answer and readback. Explicitly abstain on unsupported questions. | Keep autonomous business task planning, validated Decimal operations, deterministic verification and a consolidated verdict. The same workflow handles additional unseen questions and inputs. |

### Independent acceptance gates

Freeze the independently defined field, physical page, chunk-coverage and question populations before scoring. Use the supplied source as authority. Candidate-generated answers, model confidence, and test-pass counts do not establish assessment accuracy. A missing, unread, or unverified required item must be visible and cannot count as correct. Claim full extraction only against a complete independently checked reference. Report the precise failure and actual measurement when a gate is missed.

| Gate | Evidence required |
|---|---|
| A01 Acquisition and security | Recover 1/1 attachment byte-identically and account for 254/254 physical pages for the supplied case. Show a successful scan or an explicit hold. No unsafe data may enter the pipeline. A hold remains a hold and cannot establish downstream completion. |
| A02 Extraction and chunking | Independently verify that 100% of required readable source units and reference fields were faithfully extracted and mapped to chunks, with preserved contextual relationships and no invented required values. |
| A03 Storage and indexing | Verify 100% of required records are committed and correctly linked and every eligible chunk is indexed. Show absence of silent omissions, orphaned evidence, duplicate logical records, and unexplained mismatches. |
| A04 Answer correctness | Independently grade 100% of required answers and material claims as correct, including values, periods, scope, units, source locations and calculations. Accept zero unsupported claims and require correct abstention on unanswerable questions. |
| A05 Failure and recovery | Execute negative controls for scan failure or limits, missing page or corrupt input, failed writes or indexing errors, repeated delivery, restart, and unsupported questions. Show the correct visible failure, hold or recovery in each case without false completion. |

Exact-field accuracy is correctly matched required reference fields divided by all required reference fields, multiplied by 100. Required fields that are missing, incorrect, unread or abstained remain in the denominator. Report precision as correct predictions divided by all predictions, recall as correct required fields divided by all expected fields, and F1. Count extra unsupported predictions as false positives. Publish denominators, matching rules, coverage and per-page and per-field errors.

Submit runnable code, pinned dependencies, and one reproducible setup/run command. Report actual hardware, model and provider, costs, elapsed time, and known limits. Demonstrate a real end-to-end run with stage receipts, original/decoded SHA-256 values, a page and extraction manifest, sample chunks, committed records, an index census, retrieved evidence and answers. Provide an independent comparison against frozen truth showing mismatches, missing items and unsupported claims. Demonstrate the same connected pipeline on additional interviewer-selected unseen questions or inputs without preloaded answers, manual repairs or hidden processing. All mandatory gates must pass on the agreed independently graded assessment.

### Scope and open interpretation

- The brief leaves framework, deadline and throughput threshold open. The project retains Prakash's finalized 13-step architecture and internal target. Measure actual performance without creating a hiring acceptance threshold.
- The brief's interviewer-selected questions and inputs are examination controls. The production path must infer business tasks from the input without requiring operator questions.
- The supplied-case attachment count, page count and initial question count are independent evaluation expectations. The runtime discovers each dynamically and remains general-purpose.
- The fixture reference is for synthetic testing. The independent financial grading populations, matching rules and authoritative references must be agreed and frozen before scoring. No unreadable content was identified in the rendered requirements brief.

### Independent reference isolation

Only the evaluation runner may receive independent reference files. Keep `tests/references/` and the original assessment files out of Git. Keep independent references outside application ingestion roots, build contexts, runtime images, service-readable mounts, and default application working directories. The assessment input may be passed to intake explicitly during its authorized run. In implementation, verify that the deployed application cannot read the reference and that a distinct sentinel in the reference cannot enter extracted records, indexes, retrieval results or model requests. The evaluation runner must still be able to load it and score the outputs. Runtime isolation has not yet been tested.
