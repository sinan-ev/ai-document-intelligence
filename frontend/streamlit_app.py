import json
import math
import os
import re
import secrets
import time
from html import escape
from urllib.parse import quote
from uuid import UUID

import httpx
import streamlit as st

from frontend.access import (
    ApiSession, allows_workspace, browser_is_direct_loopback, hosted_origin,
)
from frontend.verdict_presentation import (
    comparison_label, consolidated_conclusion, financial_value, format_answer, limitation_groups,
)

TITLE = "AI Document Intelligence"
PAGES = ("Home", "Process Email", "AI Analysis", "Ask AI", "Document History", "Evaluation")
STYLE = """
<style>
.stApp { background: #ffffff; color: #141414; font-family: "Segoe UI", system-ui, sans-serif; }
[data-testid="stSidebar"] { background: #f7f8fa; border-right: 1px solid #e3e6eb; }
[data-testid="stHeader"] { background: #ffffff; }
div.block-container { max-width: 1180px; padding: 3rem clamp(1rem, 4vw, 3.5rem) 4rem; }
[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e3e6eb; border-radius: 13px; padding: 1rem; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #a8b9d6; border-radius: 13px; background: #f6f9ff; }
button[kind="primary"] { background: #174ebe; border-color: #174ebe; color: white; }
button[kind="primary"]:hover { background: #123e98; border-color: #123e98; color: white; }
button:focus-visible { outline: 2px solid #174ebe; outline-offset: 3px; }
.di-hero { background: #f6f9ff; border: 1px solid #dbe5fa; border-radius: 18px;
  padding: clamp(1.15rem, 4vw, 2.4rem); margin: .4rem 0 1rem; }
.di-hero h2 { color: #141414; font-size: clamp(1.6rem, 4vw, 2.6rem); letter-spacing: -.035em; margin: 0 0 .4rem; }
.di-hero p { color: #3f4652; margin: 0; max-width: 42rem; }
@media (max-width: 640px) {
  div.block-container { padding-top: 2.5rem; }
  div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] { min-width: min(100%, 15rem); }
}
</style>
"""
STAGES = {
    "queued": "Queued",
    "intake_blocked": "Intake blocked",
    "scan_cleared": "Scan cleared. Ready to process",
    "analysis_extraction_and_chunking": "Analyzing pages, extracting evidence and building chunks",
    "committing_evidence": "Committing evidence",
    "checking_committed_verdict": "Checking for a committed verdict",
    "indexing": "Indexing text, vectors and graph relationships",
    "planning": "Planning from the email conversation",
    "retrieving_evidence": "Retrieving and reranking evidence",
    "calculating_and_verifying": "Calculating and verifying findings",
    "verdict_committed": "Verdict committed",
    "workflow_interrupted": "Processing stopped. Committed checkpoints are retained",
}


def request(token, method, path, **kwargs):
    if not path.startswith("/") or path.startswith("//"):
        raise ValueError("Expected an API-relative path")
    if not token.permits(method, path):
        raise ValueError("Request is outside the demo scope")
    headers = {**kwargs.pop("headers", {}), "Authorization": f"Bearer {token.token}"}
    with httpx.Client(base_url=token.origin, timeout=httpx.Timeout(120, connect=5),
                      trust_env=False, follow_redirects=False) as client:
        return client.request(method, path, headers=headers, **kwargs)


def payload(response, purpose):
    if response.is_success:
        data = response.json()
        if isinstance(data, dict):
            return data
        st.error(f"{purpose}: unexpected response format.")
        return None
    st.error(f"{purpose} (HTTP {response.status_code}).")


def download(label, data, filename, key):
    st.download_button(label, json.dumps(data, ensure_ascii=False, indent=2), filename, "application/json",
                       key=key, on_click="ignore")


def display_receipt(receipt):
    st.subheader("Intake and scan")
    st.text(f"Intake {receipt['status']}")
    if receipt["status"] == "held":
        st.warning("The intake is held in quarantine. Its attachments are unavailable.")
    for index, attachment in enumerate(receipt.get("attachments", []), 1):
        scan = attachment["scan"]
        scanner = scan.get("scanner") or {}
        name = attachment.get("display_name") or f"Attachment {index}"
        st.text(f"{name} · {attachment.get('detected_type') or 'Unverified type'} · "
                f"{scan['verdict'].title()}")
        if scanner:
            st.caption(f"ClamAV {scanner['engine_version']} · signatures {scanner['database_version']}")
    with st.expander("Email metadata and integrity receipt"):
        st.caption(f"Run ID {receipt['run_id']}")
        st.json(receipt, expanded=False)


def display_evidence(token, run_id, documents, citations, key, *, label="Claim evidence"):
    if not citations:
        st.caption("No verified source citation is available for this claim.")
        return
    with st.expander(label):
        selection = f"selected-citation-{key}"
        groups = {}
        for index, citation in enumerate(citations):
            page = citation.get("page")
            group = ((citation.get("revision_id"), page) if page else
                     (None, "Email thread" if citation.get("email_metadata") is not None else "Other sources"))
            groups.setdefault(group, []).append((index, citation))
        doc_numbers = {revision: index for index, revision in enumerate(documents, 1)}
        for (revision, location), entries in groups.items():
            title = f"Page {location}" if isinstance(location, int) else location
            if revision in doc_numbers:
                title = f"Attachment {doc_numbers[revision]} · {title}"
            st.caption(title)
            for index, citation in entries:
                action = f"Open PDF · page {location}" if citation.get("page") else "Open source"
                if st.button(f"{index + 1}. {action}", key=f"citation-{key}-{index}"):
                    st.session_state[selection] = index
        index = st.session_state.get(selection)
        if index is None or index >= len(citations):
            return
        cite = citations[index]
        if cite.get("quote"):
            st.text(cite["quote"])
        if cite.get("email_metadata") is not None:
            st.caption("Original email evidence")
            st.json(cite["email_metadata"], expanded=False)
            return
        document = documents.get(cite["revision_id"])
        if not document or not cite.get("page"):
            st.warning("The original PDF page or attachment could not be verified for this citation.")
            return
        path = f"/workflow/{run_id}/documents/{document['attachment_id']}/{cite['revision_id']}"
        params = {"page": cite["page"], "source_id": cite["source_id"]}
        detail_response = request(token, "GET", path, params={**params, "view": "citation"})
        detail = detail_response.json() if detail_response.is_success else None
        verified = detail is not None and all(detail.get(field) == cite.get(field) for field in (
            "source_id", "original_sha256", "revision_id", "page", "quote", "bbox"))
        if not verified:
            st.warning("The committed source could not be matched to this citation. No region is highlighted.")
            return
        original = f"Original PDF · page {cite['page']}"
        scope = detail["highlight_scope"]
        if scope == "region_only":
            st.warning("The outline identifies the source region only. Individual values or visual marks are unverified.")
        elif scope == "source_text":
            st.caption("The outline follows the corroborated original text span. The citation retains the full table-cell coordinates.")
        elif scope != "source_box":
            st.warning("Precise coordinates could not be verified. Showing the original page without a highlight.")
            params.pop("source_id")
        preview = request(token, "GET", path, params={**params, "view": "preview"})
        if preview.status_code in {422, 503} and "source_id" in params:
            params.pop("source_id")
            preview = request(token, "GET", path, params={**params, "view": "preview"})
            st.warning("The region could not be rendered reliably. Showing the original page without a highlight.")
        if preview.is_success:
            st.image(preview.content, caption=original + (" · cited region outlined" if "source_id" in params else ""))
        else:
            st.warning("The original PDF preview could not be verified or rendered.")
        display_citation_context(detail)
        if detail.get("attributes") or detail.get("raw_readings"):
            with st.expander("Extraction diagnostics"):
                st.json({"attributes": detail["attributes"], "readings": detail["raw_readings"]}, expanded=False)


def display_citation_context(detail):
    if position := detail.get("table_position"):
        coordinates = [f"{label} {position[key]}" for key, label in (
            ("row", "Row"), ("column", "Column"), ("row_span", "Row span"), ("column_span", "Column span"),
        ) if position.get(key) is not None]
        st.text(" · ".join(coordinates))
    for key, label in (("row_headers", "Row headers"), ("column_headers", "Column headers"),
                       ("unit_context", "Units and scale"), ("footnotes", "Footnotes")):
        if rows := detail.get("context", {}).get(key):
            st.markdown(f"**{label}**")
            for row in rows:
                page = f"Page {row['page']} · " if row.get("page") else ""
                st.text(page + (row.get("text") or "Source text unavailable"))


def calculation_sources(calculations, calculation):
    by_id = {item["id"]: item for item in calculations}
    pending = list(calculation["inputs"])
    visited, sources = set(), set()
    while pending:
        operand = pending.pop()
        if operand.get("source_id"):
            sources.add((operand["revision_id"], operand["source_id"]))
        prior = operand.get("calculation_id")
        if prior in by_id and prior not in visited:
            visited.add(prior)
            pending.extend(by_id[prior]["inputs"])
    return sources


def original_question(finding, instructions):
    from app.planning.source_bindings import normalize_source_text, source_contains

    linked = finding.get("instruction_request") or {}
    objective = linked.get("quote") or finding.get("objective") or ""
    candidates = []
    for instruction in instructions:
        citation = instruction.get("citation") or {}
        quote = citation.get("quote")
        if (instruction.get("status") == "applicable" and citation.get("email_metadata") is not None
                and (not linked or citation.get("source_id") == linked.get("source_id"))
                and isinstance(quote, str) and source_contains(quote, instruction["request"])
                and normalize_source_text(instruction["request"]) == normalize_source_text(objective)):
            candidates.append(instruction["request"])
    return candidates[0] if len(candidates) == 1 else None


def calculation_formula(calculation):
    operation = calculation["operation"]
    if operation == "reconcile":
        directions = calculation.get("reconciliation", {}).get("component_directions")
        if directions:
            components = " ".join(f"{'+' if direction == 'add' else '−'} Operand {i}"
                                  for i, direction in enumerate(directions, 1)).removeprefix("+ ")
            return f"({components}) − reported total"
        return "Calculated total − reported total"
    return {
        "sum": "Sum of the listed operands",
        "mean": "Sum of the listed operands ÷ number of operands",
        "absolute_change": "Last operand − first operand",
        "difference": "First operand − last operand",
        "percentage_point_difference": "First percentage − last percentage",
        "percent_change": "(Last operand − first operand) ÷ first operand × 100",
        "ratio": "First operand ÷ last operand",
        "share_percent": "First operand ÷ last operand × 100",
        "compare": "Compare the first operand with the last operand",
    }.get(operation)


def highlight_values(text):
    parts = re.split(r"(?<![\w])([+−-]?(?:\d[\d,]*)(?:\.\d+)?(?:\s*(?:%|percentage points\b|percent\b))?)", text)
    markup = "".join(f"<strong>{escape(part)}</strong>" if index % 2 else escape(part)
                     for index, part in enumerate(parts))
    st.markdown(f'<div style="white-space: pre-wrap">{markup}</div>', unsafe_allow_html=True)


def display_finding(finding, token, run_id, documents, key, *, number=None, instructions=()):
    if number is not None:
        st.subheader(f"{number}. Question")
    original = original_question(finding, instructions)
    if original:
        st.caption("Verified original email excerpt")
        st.text(original)
    if finding.get("objective"):
        if not original:
            st.caption("Planned question")
            st.text(finding["objective"])
            if number is not None:
                st.caption("A verbatim question link is unavailable in this saved verdict.")
    st.markdown("**Answer**")
    status = finding["status"]
    badges = {"reported": "Verified", "calculated": "Verified", "documented_decision": "Verified",
              "partial": "Partial", "abstained": "Insufficient evidence"}
    color = {"Verified": "green", "Partial": "orange", "Insufficient evidence": "red"}
    badge = badges.get(status, "Verification status unavailable")
    st.badge(badge, color=color.get(badge, "gray"))
    if finding["status"] == "abstained":
        st.warning("Could not establish this from verified evidence.")
    elif finding["status"] == "partial":
        st.warning("Verified evidence supports only part of this answer.")
    if finding.get("decision"):
        st.text(f"Documented decision: {finding['decision']}")
    if finding.get("thread_facts"):
        for fact in finding["thread_facts"]:
            st.text(f"{fact['kind'].replace('_', ' ').capitalize()} (email thread) · {fact['quote']}")
    elif finding.get("answer"):
        highlight_values(format_answer(finding["answer"]))
    elif finding["status"] == "reported":
        for citation in finding["citations"]:
            if citation.get("quote"):
                highlight_values(citation["quote"])
    if finding.get("approval", {}).get("status") in {"abstained", "not_established"}:
        st.warning("Formal approval could not be established from verified evidence.")
    calculations = finding["calculations"]
    citations = finding["citations"]
    for index, calculation in enumerate(calculations):
        operation = calculation["operation"].replace("_", " ").title()
        reconciliation = calculation.get("reconciliation")
        if calculation["operation"] == "compare" and calculation.get("unit") == "ordering":
            st.metric("Comparison", comparison_label(calculation))
        else:
            label = ("Reconciliation residual" if reconciliation else
                     "Difference between compared amounts" if calculation.get("comparison") else operation)
            st.metric(label, financial_value(calculation))
        if formula := calculation_formula(calculation):
            st.caption(f"Formula: {formula}")
        if reconciliation:
            for field, label in (("calculated_total", "Calculated total"), ("reported_total", "Reported total")):
                st.text(f"{label} · {financial_value({**calculation, 'value': reconciliation[field]})}")
        for operand_index, operand in enumerate(calculation["inputs"], 1):
            label = operand.get("metric") or ("Prior calculation" if operand.get("calculation_id") else "Source value")
            if reconciliation and operand_index == len(calculation["inputs"]):
                label = f"Reported total · {label}"
            periods = ", ".join(operand.get("periods", ()))
            st.text(" · ".join(filter(None, (f"Operand {operand_index}: {label}", periods,
                                              financial_value(operand)))))
        sources = calculation_sources(calculations, calculation)
        operand_citations = [cite for cite in citations if (cite["revision_id"], cite["source_id"]) in sources]
        display_evidence(token, run_id, documents, operand_citations, f"{key}-operand-{index}",
                         label="Calculation operand evidence")
    for conclusion in finding.get("conclusions", ()):
        operation = conclusion["operation"].replace("_", " ").capitalize()
        outcome = conclusion["outcome"].replace("_", " ")
        st.text(f"{operation} · {outcome}")
    display_evidence(token, run_id, documents, citations, key,
                     label="Evidence explaining the abstention" if finding["status"] == "abstained" else "Claim evidence")
    with st.expander("Source citations and exact calculation values"):
        st.json({"reason": finding.get("reason"), "citations": finding["citations"],
                 "calculations": finding["calculations"]}, expanded=False)


def display_verdict(verdict, token, run_id, *, searchable=False):
    st.subheader("Business verdict")
    findings = verdict["findings"]
    answers = sum(item["status"] in {"reported", "calculated", "documented_decision"} for item in findings)
    partial = sum(item["status"] == "partial" for item in findings)
    abstained = sum(item["status"] == "abstained" for item in findings)
    with st.container(border=True):
        st.markdown("**Consolidated verdict**")
        if conclusion := consolidated_conclusion(findings):
            st.write(conclusion)
        st.caption(verdict["status"].replace("_", " ").capitalize())
        columns = st.columns(4)
        for column, label, count in zip(columns, ("Verified", "Partial", "Insufficient evidence", "Limitations"),
                                        (answers, partial, abstained, len(verdict["limitations"])), strict=True):
            column.metric(label, count)
    with st.expander("Applicable and superseded instructions", expanded=True):
        for instruction in verdict["instructions"]:
            st.text(f"{instruction['status'].title()}: {instruction['request']}")
            st.json(instruction["citation"], expanded=False)
    st.subheader("Autonomous answers")
    documents = {document["revision_id"]: document for document in verdict["documents"]}
    query = st.text_input("Search findings in this verdict", key=f"search-{run_id}") if searchable else ""
    query = query.strip().casefold()
    matches = 0
    for index, finding in enumerate(findings):
        if query and query not in json.dumps(finding, ensure_ascii=False).casefold():
            continue
        matches += 1
        with st.container(border=True):
            display_finding(finding, token, run_id, documents, f"verdict-{verdict['verdict_id']}-{index}",
                            number=index + 1, instructions=verdict["instructions"])
    if query and not matches:
        st.info("No findings match that search. The saved verdict and download are unchanged.")
    if verdict["limitations"] or verdict["planning_uncertainties"]:
        st.warning("The verdict contains unresolved evidence or planning limitations.")
    with st.expander("Limitations and run evidence"):
        st.caption(f"Verdict ID {verdict['verdict_id']}")
        for category, items in limitation_groups(verdict["limitations"]).items():
            st.markdown(f"**{category}** · {len(items)}")
            scoped = {}
            for item in items:
                scope = item.get("task") or "Document-level; no question assigned"
                reason = item.get("reason", "Unspecified limitation").replace("_", " ")
                scoped[scope, reason] = scoped.get((scope, reason), 0) + 1
            for (scope, reason), count in scoped.items():
                st.text(f"{scope} · {reason} ({count})")
        if verdict["planning_uncertainties"]:
            st.markdown("**Planning uncertainties**")
            for item in verdict["planning_uncertainties"]:
                st.text(item)
        st.json({key: verdict[key] for key in ("limitations", "planning_uncertainties", "documents", "ai_audit")},
                expanded=False)
    download("Download verdict and citations", verdict, "business-verdict.json", "verdict-download")


def display_extraction(extraction, *, visual_preview=None):
    if extraction is None:
        st.warning("No committed extraction receipt is available for this physical page.")
        return
    for region in extraction["regions"]:
        for element in region["elements"]:
            if element["kind"] in {"chart_or_figure", "image"}:
                with st.expander(f"{element['kind'].replace('_', ' ').title()} · {region['region_id']}"):
                    if element["supporting"]:
                        st.caption("Supporting visual reading")
                    if element["attributes"].get("coordinate_precision") == "figure_scope_only":
                        st.warning("Coordinates identify the figure only. Individual marks or relationships are unverified.")
                    chart = element["attributes"].get("chart")
                    if chart:
                        display_chart(chart)
                    st.json(element, expanded=False)
                if visual_preview:
                    visual_preview(element)
        if outcome := region.get("visual_outcome"):
            st.caption(f"Visual region {region['region_id']} · {outcome}")
        if region["status"] in {"preserved", "blocked", "failed"} or region["uncertainty"]:
            st.warning(f"Region {region['region_id']} · {region['status']} · {region['reason']}")
    with st.expander("Raw extraction, tool attempts and source coordinates"):
        st.json(extraction, expanded=False)


def display_chart(chart):
    columns, rows = chart["columns"], chart["rows"]
    if len(columns) < 2 or len(set(columns)) != len(columns) or not rows or any(
            len(row) != len(columns) for row in rows):
        return
    st.caption("Reconstructed values from extraction")
    st.dataframe([dict(zip(columns, row, strict=True)) for row in rows], hide_index=True)
    try:
        values = [[str(row[0]), *(float(value) for value in row[1:])] for row in rows]
    except (ValueError, TypeError, OverflowError):
        return
    if all(math.isfinite(value) for row in values for value in row[1:]):
        st.caption("Generated visualization of the extracted values")
        st.bar_chart([dict(zip(columns, row, strict=True)) for row in values], x=columns[0], y=columns[1:])


def document_panel(token, run_id, verdict):
    st.subheader("Document evidence")
    documents = {document["revision_id"]: document for document in verdict["documents"]}
    if not documents:
        st.info("No document evidence is available for this report.")
        return
    labels = {key: f"Attachment {index}" for index, key in enumerate(documents, 1)}
    revision = st.selectbox("Document", list(documents), format_func=labels.get, key=f"document-{run_id}")
    document = documents[revision]
    path = f"/workflow/{run_id}/documents/{document['attachment_id']}/{revision}"
    summary = payload(request(token, "GET", path), "Page coverage is unavailable")
    if summary is None:
        return
    with st.expander("Reconstructed email conversation"):
        for segment in summary["email_segments"]:
            st.text(segment["text"])
            st.json({"source_id": segment["id"], "metadata": segment["attributes"]}, expanded=False)
    if st.button("Load retrieved evidence"):
        retrieval = payload(request(token, "GET", path, params={"view": "retrieval",
                            "verdict_id": verdict["verdict_id"]}), "Retrieved evidence is unavailable")
        if retrieval is not None:
            st.json(retrieval, expanded=False)
            download("Download retrieved evidence", retrieval, "retrieved-evidence.json", "retrieval-download")
    pages = {item["page"]: item for item in summary["pages"]}
    st.text(f"{len(pages)} of {summary['page_count']} physical pages accounted for")
    if not summary["coverage_complete"]:
        st.warning("The physical page inventory is incomplete.")
    st.dataframe(summary["pages"], hide_index=True)
    if not pages:
        return
    page = st.selectbox("Physical page", list(pages), key=f"page-{revision}")
    page_data = payload(request(token, "GET", path, params={"page": page}), "Page evidence is unavailable")
    if page_data is None:
        return
    units = page_data["units"]
    st.markdown("#### Readable text")
    for unit in units:
        if unit["kind"] not in {"table", "cell"}:
            st.text(unit["text"])
    table_ids = dict.fromkeys(unit["id"] if unit["kind"] == "table" else unit["parent_table"]
                              for unit in units if unit["kind"] in {"table", "cell"})
    for table_id in table_ids:
        st.markdown("#### Reconstructed table")
        if table_id:
            st.text(table_id)
        else:
            st.warning("These cells have no committed parent table.")
        cells = [unit for unit in units if unit["kind"] == "cell" and unit["parent_table"] == table_id]
        st.dataframe([{key: cell[key] for key in ("row", "column", "text", "role", "row_span", "column_span")}
                      for cell in cells], hide_index=True)
    def visual_preview(element):
        # The extraction receipt carries the recorded source box. The API still
        # checks the raw reading and selects the permitted highlighting scope.
        cite = {"source_id": "raw:" + element["element_id"], "revision_id": revision,
                "page": page, "bbox": element["bbox"], "quote": element["raw_text"],
                "original_sha256": document["pdf_sha256"]}
        display_evidence(token, run_id, documents, [cite], f"visual-{revision}-{element['element_id']}",
                         label="Original visual source")

    display_extraction(page_data["extraction"], visual_preview=visual_preview)

    if st.button("Preview original page"):
        response = request(token, "GET", path, params={"view": "preview", "page": page})
        if response.is_success:
            st.image(response.content, caption=f"Original PDF · page {page}")
        else:
            st.error(f"Original preview unavailable (HTTP {response.status_code}).")
    citations = {cite["source_id"]: cite for finding in verdict["findings"] for cite in finding["citations"]
                 if cite["revision_id"] == revision and cite["page"] == page}
    if citations:
        display_evidence(token, run_id, documents, list(citations.values()), f"document-{revision}-{page}")
    download("Download page evidence", page_data, f"page-{page}-evidence.json", "page-download")
    if st.button("Prepare full document evidence"):
        export = payload(request(token, "GET", path, params={"view": "export"}), "Document export is unavailable")
        if export is not None:
            download("Download full document evidence", export, f"evidence-{revision}.json", "document-download")


STAGE_NAMES = {
    "intake": "Email intake",
    "security": "Malware scanning",
    "preprocessing": "Page analysis and preparation",
    "extraction": "Text, table and visual extraction",
    "reconstruction": "Evidence reconstruction",
    "chunking": "Document chunking",
    "storage": "Evidence storage",
    "indexing": "Vector, lexical and graph indexing",
    "planning": "Task planning",
    "retrieval": "Evidence retrieval and reranking",
    "reasoning": "Finding proposals",
    "verification": "Verification and report publication",
    "evaluation": "Independent evaluation",
}
CLOUD_DISCLOSURE = (
    "By clicking the button, you authorize sending email content and selected evidence to Groq "
    "for planning and analysis after the attachments pass malware scanning."
)


def show_progress(status):
    current = status["stage"]
    st.info(STAGE_NAMES.get(current) or STAGES.get(current, "Processing status unavailable"))
    if status.get("detail"):
        st.warning(status["detail"])
    diagnostic = status.get("failure_diagnostic")
    if isinstance(diagnostic, dict):
        code, error_type = diagnostic.get("error_code"), diagnostic.get("error_type")
        component, function, line = (diagnostic.get(key) for key in ("component", "function", "line"))
        if (isinstance(code, str) and isinstance(error_type, str)
                and (component is None or isinstance(component, str))
                and (function is None or isinstance(function, str))
                and (line is None or type(line) is int)):
            location = f" at {component}:{line} ({function})" if component and function and line else ""
            st.caption(f"Sanitized failure diagnostic: {code} ({error_type}){location}.")
    if status.get("recovery"):
        st.caption("Recovery attempt. Existing checkpoints are reused when they pass validation.")
    if "elapsed_ms" in status:
        seconds = int(status["elapsed_ms"] / 1000)
        st.caption(f"Elapsed {seconds // 60}m {seconds % 60:02d}s")
    pages = status.get("pages", {}).values()
    if pages:
        total = sum(item["total"] for item in pages)
        accounted = sum(item.get("accounted", 0) for item in pages)
        extracted = sum(item.get("extracted", 0) for item in pages)
        st.caption(f"PDF pages discovered: {total}. Accounted for: {accounted}. Extracted: {extracted}.")
        if accounted:
            blank, partial, failed = (sum(item.get(key, 0) for item in pages)
                                      for key in ("blank", "partial", "failed"))
            st.caption(f"Blank: {blank}. Partial: {partial}. Failed: {failed}.")
    if status.get("extraction_jobs"):
        st.caption(f"Extraction jobs saved to checkpoints: {status['extraction_jobs']}.")
    if status.get("extraction_jobs_reused"):
        st.caption(f"Verified extraction jobs reused: {status['extraction_jobs_reused']}.")
    if status.get("resumable_extraction_jobs"):
        st.caption(f"Verified extraction jobs ready to resume: {status['resumable_extraction_jobs']}.")
    if status.get("stages"):
        labels = {"independent": "Evaluated separately", "pending": "Pending", "reused": "Receipt reused"}
        st.dataframe([
            {"Stage": label, "Status": labels.get(item["status"], item["status"].title()),
             "Time": f"{item['duration_ms'] / 1000:.2f} s" if item["duration_ms"] is not None else "",
             "Checkpoint hits": item["checkpoint_hits"]}
            for name, label in STAGE_NAMES.items() if (item := status["stages"].get(name))
        ], hide_index=True)


@st.fragment(run_every="2s")
def progress(run_id, token):
    if token.trusted:
        if not direct_loopback_session():
            st.rerun()
    elif (token.hosted and not st.user.is_logged_in) or (
            not token.hosted and time.time() >= st.session_state.get("access_until", 0)):
        st.rerun()
    try:
        response = request(token, "GET", f"/workflow/{run_id}/progress")
        status = payload(response, "Progress unavailable")
        if not status:
            return
        show_progress(status)
        if status["status"] == "running":
            return
        st.session_state.workflow_status = status
        if status["status"] == "complete":
            st.session_state.active_review = run_id
            st.session_state.next_page = "AI Analysis"
        st.rerun()
    except (httpx.HTTPError, ValueError):
        st.error("The API could not report progress.")


def browser_access(settings, token):
    from app.core.browser_access import CHALLENGE_SECONDS, SESSION_SECONDS, credential_stamp, redeem
    from app.core.exceptions import PipelineError

    now = time.time()
    stamp = credential_stamp(token)
    session = st.session_state
    if session.get("access_until", 0) > now and session.get("access_stamp") == stamp:
        return True
    if "access_until" in session:
        session.clear()
    if session.get("request_deadline", 0) <= now:
        session.request_id = secrets.token_hex(16)
        session.request_deadline = now + CHALLENGE_SECONDS
    st.subheader("Approve this browser")
    st.write("Run this command from the trusted local terminal that launched the app, then confirm here.")
    st.code(rf".\.venv\Scripts\python.exe -B -m app.core.browser_access approve {session.request_id}",
            language="powershell")
    if st.button("Confirm local approval", type="primary"):
        try:
            approved = redeem(settings.data_dir, token, session.request_id, now=now)
        except PipelineError:
            approved = False
        if approved:
            del session.request_id
            del session.request_deadline
            session.access_until = now + SESSION_SECONDS
            session.access_stamp = stamp
            st.rerun()
        st.warning("Approval is missing or expired. Run the displayed command and try again.")
    return False


def navigate(page):
    st.session_state.navigation = page


def home(token):
    st.markdown(
        '<section class="di-hero"><h2>From email to evidence-backed decisions</h2>'
        '<p>Review the conversation, follow the findings to their source, and see what the evidence can establish.</p>'
        '</section>', unsafe_allow_html=True)
    if token.demo_run:
        st.caption("Local demo · saved synthetic evidence · read-only")
        if item := demo_activity(token):
            received, cleared = st.columns(2)
            received.metric("Saved demo reviews", 1)
            cleared.metric("Scan-cleared demo reviews", int(item["status"] == "accepted"))
            st.dataframe([activity_row(item)], hide_index=True, width="stretch")
        st.button("Open AI Analysis", type="primary", on_click=navigate, args=("AI Analysis",))
        return
    new, saved = st.columns(2)
    with new, st.container(border=True):
        st.subheader("Start a review")
        st.write("Choose an EML and approve cloud processing when you're ready.")
        st.button("Start a review", type="primary", on_click=navigate, args=("Process Email",))
    with saved, st.container(border=True):
        st.subheader("Revisit a review")
        st.write("Open a saved run to inspect its verdict, calculations and source pages.")
        st.button("Browse saved reviews", on_click=navigate, args=("Document History",))
    try:
        response = request(token, "GET", "/intake/history", params={"limit": 25}, timeout=8)
    except httpx.HTTPError:
        st.warning("Recent activity is unavailable. Check API status before submitting an email.")
        return
    result = payload(response, "Recent activity unavailable")
    if not result or "items" not in result:
        return
    items = result["items"]
    st.subheader("Workspace activity")
    st.caption("Based on up to 25 most recent intake receipts.")
    received, cleared, held = st.columns(3)
    received.metric("Saved intakes", len(items))
    cleared.metric("Scan cleared", sum(item["status"] == "accepted" for item in items))
    held.metric("Quarantined", sum(item["status"] == "held" for item in items))
    st.subheader("Recent emails")
    if items:
        st.dataframe([activity_row(item) for item in items[:5]], hide_index=True, width="stretch")
    else:
        st.info("New intake receipts will appear here after submission.")


def activity_row(item):
    return {"Email": item["subject"] or "Untitled email", "Intake status": item["status"].title(),
            "Recorded (UTC)": item["recorded_at"].replace("T", " ")[:19]}


def demo_activity(token):
    receipt = payload(request(token, "GET", f"/intake/{token.demo_run}"), "Demo receipt unavailable")
    if receipt is None:
        return None
    scan_times = [a["scan"]["checked_at"] for a in receipt.get("attachments", [])
                  if a["scan"].get("checked_at")]
    return {"run_id": token.demo_run, "status": receipt["status"], "recorded_at": max(scan_times, default="Unavailable"),
            "subject": next(iter((receipt.get("email_metadata") or {}).get("subject", [])), "")}


def process_email(token):
    st.header("Process Email")
    if token.demo_run:
        st.info("Uploads and processing are available in the authenticated workspace.")
        return
    run_id = st.query_params.get("run")
    status = st.session_state.get("workflow_status")
    if run_id:
        try:
            if str(UUID(run_id)) != run_id:
                raise ValueError
        except ValueError:
            del st.query_params["run"]
            st.rerun()
        if not status or status["run_id"] != run_id:
            progress(run_id, token)
            if st.button("Clear this run from the browser"):
                del st.query_params["run"]
                st.rerun()
            return
        show_progress(status)
        if status["status"] in {"failed", "interrupted", "idle", "held"}:
            result = request(token, "GET", f"/intake/{run_id}")
            if result.is_success:
                receipt = result.json()
                display_receipt(receipt)
                if receipt["status"] == "accepted" and status["status"] != "held":
                    st.caption(CLOUD_DISCLOSURE)
                    if st.button("Resume Processing"):
                        started = request(token, "POST", f"/workflow/{run_id}/start",
                                          params={"cloud_authorized": "true"})
                        if payload(started, "Could not resume processing"):
                            st.session_state.workflow_status = None
                            st.rerun()
        if st.button("Process another email"):
            del st.query_params["run"]
            st.session_state.workflow_status = None
            st.rerun()
        return
    with st.form("eml_intake", border=True):
        upload = st.file_uploader("Choose an EML file", type=["eml"])
        st.caption(CLOUD_DISCLOSURE)
        submitted = st.form_submit_button("Process Email", type="primary")
    if not submitted:
        return
    if upload is None:
        st.error("Choose an EML file.")
        return
    upload.seek(0)
    with st.spinner("Uploading the original email"):
        try:
            response = request(token, "POST", "/workflow/eml",
                               params={"background": "true", "cloud_authorized": "true"},
                               timeout=httpx.Timeout(180, connect=5),
                               headers={"Content-Type": "message/rfc822", "Content-Length": str(upload.size),
                                        "X-EML-Filename": quote(upload.name, safe="")},
                               content=iter(lambda: upload.read(64 * 1024), b""))
        except httpx.HTTPError as exc:
            st.error(
                f"Upload communication error ({type(exc).__name__}). "
                "Check Document History before submitting again."
            )
            return
    if response.status_code == 409:
        st.warning("Another email is being processed. Check Document History before trying again.")
        return
    result = payload(response, "Could not queue the email")
    if not result:
        return
    if not isinstance(result.get("run_id"), str):
        st.error("The API did not return a workflow identifier.")
        return
    st.session_state.workflow_status = None
    st.session_state.active_review = None
    st.query_params["run"] = result["run_id"]
    st.rerun()


def select_review(token, page):
    if token.demo_run:
        item = demo_activity(token)
        if item:
            st.caption(item["subject"] or "Saved synthetic review")
            return token.demo_run
        return None
    offset = st.session_state.get("history_offset", 0)
    result = payload(request(token, "GET", "/intake/history", params={"offset": offset}), "History unavailable")
    if result is None:
        return
    previous, following = st.columns(2)
    if previous.button("Previous reviews", disabled=not offset, key=f"previous-{page}"):
        st.session_state.history_offset = max(0, offset - 25)
        st.rerun()
    if following.button("More reviews", disabled=not result["more"], key=f"more-{page}"):
        st.session_state.history_offset = offset + 25
        st.rerun()
    current = result["items"]
    if page == "history":
        with st.form("history-filter", border=False):
            query = st.text_input("Search email subject, attachment name, status or run ID")
            st.form_submit_button("Search this page")
        normalized = query.strip().casefold()
        if normalized:
            filtered = []
            for item in current:
                if normalized in " ".join((item["subject"] or "", item["status"], item["run_id"])).casefold():
                    filtered.append(item)
                    continue
                response = request(token, "GET", f"/intake/{item['run_id']}")
                detail = payload(response, "Attachment search incomplete")
                if detail and any(normalized in (attachment.get("display_name") or "").casefold()
                                  for attachment in detail.get("attachments", [])):
                    filtered.append(item)
            current = filtered
            st.caption(f"{len(current)} matching reviews on this history page.")
        if current:
            st.dataframe([activity_row(item) for item in current], hide_index=True, width="stretch")
    items = {item["run_id"]: item for item in current}
    if not items:
        st.info("There are no saved reviews on this page.")
        return
    def label(key):
        item = items[key]
        subject = item["subject"] or "Untitled email"
        return f"{subject} · {item['recorded_at'][:10]} · {item['status'].title()}"

    ids = list(items)
    active = st.session_state.get("active_review")
    run_id = st.selectbox("Saved review", ids, index=ids.index(active) if active in items else 0,
                          format_func=label, key=f"review-{page}-{offset}")
    st.session_state.active_review = run_id
    return run_id


def read_saved_verdict(token, run_id, *, verdict_id=None):
    options = {"params": {"verdict_id": verdict_id}} if verdict_id else {}
    response = request(token, "GET", f"/workflow/{run_id}", **options)
    if response.status_code in {404, 423}:
        st.info("A verdict is unavailable for this review.")
        return None
    return payload(response, "Verdict unavailable")


def processing_history(token):
    st.header("Document History")
    run_id = select_review(token, "history")
    if run_id is None:
        return
    receipt = payload(request(token, "GET", f"/intake/{run_id}"), "Intake receipt unavailable")
    if receipt is None:
        return
    display_receipt(receipt)
    if receipt["status"] != "accepted":
        return
    response = request(token, "GET", f"/workflow/{run_id}")
    if response.status_code == 404:
        st.info("A verdict has not been committed for this review.")
        if token.demo_run:
            return
        if st.button("Continue this review"):
            st.query_params["run"] = run_id
            st.session_state.workflow_status = None
            st.session_state.next_page = "Process Email"
            st.rerun()
        return
    verdict = payload(response, "Verdict unavailable")
    if verdict:
        display_verdict(verdict, token, run_id, searchable=True)
        st.button("Explore document evidence", type="primary", on_click=navigate, args=("AI Analysis",))


def document_intelligence(token):
    st.header("AI Analysis")
    ready = st.session_state.get("workflow_status")
    just_processed = ready and ready["status"] == "complete" and ready["run_id"] == st.query_params.get("run")
    run_id = ready["run_id"] if just_processed else select_review(token, "document")
    verdict_id = ready.get("verdict_id") if just_processed else None
    if run_id and (verdict := read_saved_verdict(token, run_id, verdict_id=verdict_id)):
        if ready and ready["run_id"] == run_id and ready["status"] == "complete":
            with st.expander("Processing progress and timings"):
                show_progress(ready)
        summary, evidence = st.tabs(("Business analysis", "Documents and original evidence"))
        with summary:
            display_verdict(verdict, token, run_id)
        with evidence:
            document_panel(token, run_id, verdict)


def ask_ai(token):
    st.header("Ask AI")
    st.write("Ask a follow-up against a saved review and inspect the original sources used to answer it.")
    run_id = select_review(token, "ask")
    if run_id is None:
        return
    verdict = read_saved_verdict(token, run_id)
    if verdict is None:
        return
    if token.demo_run:
        st.info("Ask AI questions are available in the authenticated workspace.")
        st.button("Open saved answers", on_click=navigate, args=("AI Analysis",))
        return
    documents = {item["revision_id"]: item for item in verdict["documents"]}
    labels = {revision: f"Attachment {index}" for index, revision in enumerate(documents, 1)}
    revision = st.selectbox("Indexed document", list(documents), format_func=labels.get)
    binding = (run_id, verdict["verdict_id"], revision)
    if st.session_state.get("ask_binding") != binding:
        st.session_state.ask_binding = binding
        st.session_state.ask_turns = []
        st.session_state.ask_context = None
        st.session_state.ask_number = 0
    st.button("Open document evidence", on_click=navigate, args=("AI Analysis",))
    if st.button("Start a new conversation"):
        st.session_state.ask_turns = []
        st.session_state.ask_context = None
    consent = st.checkbox("Allow Groq to process my questions, recent conversation and selected evidence.",
                          key=f"ask-consent-{verdict['verdict_id']}-{revision}")
    for number, question, result in st.session_state.ask_turns:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            show_follow_up(token, binding, documents[revision]["attachment_id"], number, result)
    question = st.chat_input("Ask about this document", max_chars=1200, disabled=not consent)
    if question and question.strip() and consent:
        with st.spinner("Retrieving evidence and verifying the answer"):
            result = payload(request(token, "POST", f"/workflow/{run_id}/questions", timeout=360, json={
                "verdict_id": verdict["verdict_id"], "revision_id": revision, "question": question,
                "context": st.session_state.ask_context, "cloud_authorized": True,
            }), "Follow-up answer unavailable")
        if result:
            st.session_state.ask_context = result.pop("context")
            st.session_state.ask_number += 1
            st.session_state.ask_turns = [*st.session_state.ask_turns[-3:],
                                          (st.session_state.ask_number, question, result)]
            st.rerun()


def show_follow_up(token, binding, attachment_id, number, result):
    run_id, _, revision = binding
    documents = {revision: {"attachment_id": attachment_id}}
    for index, finding in enumerate(result["findings"]):
        display_finding(finding, token, run_id, documents, f"ask-{run_id}-{revision}-{number}-{index}")
    if result["uncertainties"] or result["limitations"]:
        with st.expander("Uncertainties and evidence limitations"):
            st.json({"uncertainties": result["uncertainties"], "limitations": result["limitations"]})
    status = result["retrieval"]
    if status and (status["reranker"] not in {"complete", "no_candidates"}
                   or any(value != "complete" for value in status["graph"])):
        st.warning("Hybrid retrieval ran with reduced graph or reranker coverage.")


def evaluation(token):
    st.header("Evaluation")
    st.write("Inspect observed execution and evidence coverage for a saved review.")
    run_id = select_review(token, "evaluation")
    if run_id is None or not (verdict := read_saved_verdict(token, run_id)):
        return
    documents = verdict["documents"]
    coverage, chunks, timing = st.columns(3)
    coverage.metric("Physical pages recorded", sum(document["pages"] for document in documents))
    chunks.metric("Committed chunks", sum(document["chunks"] for document in documents))
    duration = verdict.get("duration_ms")
    timing.metric("Recorded workflow time", f"{duration / 1000:.1f} s" if duration is not None else "Unavailable")
    st.caption("Recorded attempt duration. Recovery history can include additional time.")
    st.subheader("Security, indexing and retrieval")
    st.dataframe([
        {"Document": f"Attachment {i}", "Malware scan": (doc.get("scan") or {}).get("verdict", "Unmeasured"),
         "Vector coverage": (doc.get("vector") or {}).get("complete", "Unmeasured"),
         "Graph reconciled": (doc.get("graph") or {}).get("complete", "Unmeasured"),
         "Reranker": (doc.get("retrieval") or {}).get("reranker", "Unmeasured")}
        for i, doc in enumerate(documents, 1)
    ], hide_index=True)
    audit = verdict.get("ai_audit", [])
    if audit:
        st.subheader("Provider usage")
        st.dataframe([{"Model": call.get("model"), "Status": call.get("http_status"),
                       "Tokens": (call.get("usage") or {}).get("total_tokens"),
                       "Estimated USD": call.get("estimated_usd")} for call in audit], hide_index=True)
    else:
        st.caption("Provider usage and estimated cost are unmeasured for this receipt.")
    st.subheader("Stage evidence")
    for i, doc in enumerate(documents, 1):
        with st.expander(f"Attachment {i} · timing, RAM and page coverage"):
            timing = (doc.get("retrieval") or {}).get("timing") or {}
            vector = doc.get("vector") or {}
            st.dataframe([worker_measurement(name, duration, peak) for name, duration, peak in (
                ("Malware scan", (doc.get("scan") or {}).get("duration_ms"), None),
                ("Vector indexing", vector.get("duration_ms"), vector.get("peak_working_set_bytes")),
                ("Retrieval embedding", timing.get("embedding_ms"), timing.get("embedding_peak_bytes")),
                ("Reranking", timing.get("reranker_ms"), timing.get("reranker_peak_bytes")),
            )], hide_index=True)
            if st.button("Load recorded extraction coverage", key=f"evaluation-extraction-{i}"):
                path = f"/workflow/{run_id}/documents/{doc['attachment_id']}/{doc['revision_id']}"
                detail = payload(request(token, "GET", path, params={"view": "export"}), "Extraction evidence unavailable")
                if detail:
                    show_extraction_metrics(detail.get("manifests", {}))
    if verdict["limitations"] or verdict["planning_uncertainties"]:
        st.warning("This review has recorded evidence or planning limitations.")
        st.json({"limitations": verdict["limitations"], "planning_uncertainties": verdict["planning_uncertainties"]},
                expanded=False)
    st.subheader("Independent assessment")
    st.caption("Accuracy and regression results are not available through this API. The independent evaluator records them offline.")
    download("Download execution evidence", {"documents": documents, "duration_ms": duration, "ai_audit": audit,
             "limitations": verdict["limitations"], "planning_uncertainties": verdict["planning_uncertainties"]},
             "execution-evidence.json", "evaluation-download")


def worker_measurement(stage, duration_ms, peak_bytes):
    return {"Stage": stage, "Recorded time": f"{duration_ms / 1000:.2f} s" if duration_ms is not None else "Unmeasured",
            "Peak worker RAM": f"{peak_bytes / (1024**2):.0f} MiB" if peak_bytes is not None else "Unmeasured"}


def show_extraction_metrics(manifests):
    extraction = manifests.get("extraction", {})
    pages = extraction.get("pages")
    if pages is None:
        st.caption("Committed extraction coverage is unavailable.")
        return
    st.dataframe([{"Physical page": page["page_number"], "Extraction status": page["status"]} for page in pages],
                 hide_index=True)
    attempts = [attempt for page in pages for region in page["regions"] for attempt in region["attempts"]]
    peaks = [attempt["peak_working_set_bytes"] for attempt in attempts
             if attempt.get("peak_working_set_bytes") is not None]
    st.dataframe([worker_measurement("Extraction", extraction.get("duration_ms"), max(peaks, default=None))],
                 hide_index=True)


def system_status(token):
    health = payload(request(token, "GET", "/health"), "API unavailable")
    if health and health["status"] == "ok":
        st.success("API reachable")


def local_session(*, trusted=False):
    from app.core.browser_access import private_listener
    from app.core.config import load_settings
    from app.core.exceptions import PipelineError

    if not private_listener(st.get_option("server.address"), st.get_option("server.enableXsrfProtection"),
                            st.get_option("server.enableCORS")):
        st.error("Start Streamlit on the private loopback address using the documented command.")
        return None
    if trusted and not direct_loopback_session():
        st.error("Trusted mode requires a direct loopback browser connection.")
        return None
    try:
        settings = load_settings()
    except PipelineError:
        st.error("Private intake authorization is unavailable.")
        return None
    key = settings.intake_api_key.get_secret_value() if settings.intake_api_key else ""
    if not key:
        st.error("Private intake authorization is unavailable.")
        return None
    return ApiSession(key, trusted=trusted) if trusted or browser_access(settings, key) else None


def direct_loopback_session():
    return browser_is_direct_loopback(st.get_option("server.address"), st.get_option("server.port"),
                                      st.context.headers, remote_ip=st.context.ip_address,
                                      embedded=st.context.is_embedded)


def demo_session():
    from app.core.browser_access import private_listener
    from app.core.config import load_settings
    from app.core.exceptions import PipelineError

    address = st.get_option("server.address")
    if (not private_listener(address, st.get_option("server.enableXsrfProtection"), st.get_option("server.enableCORS"))
            or not direct_loopback_session()):
        st.error("Demo mode requires a direct, protected loopback browser connection.")
        return None
    run = os.getenv("DOCINTEL_DEMO_RUN_ID", "")
    expected = os.getenv("DOCINTEL_DEMO_EMAIL_SHA256", "")
    try:
        if str(UUID(run)) != run or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Missing demo identity")
        settings = load_settings()
    except (ValueError, PipelineError):
        st.error("Configure the saved synthetic run and its EML hash before starting demo mode.")
        return None
    key = settings.intake_api_key.get_secret_value() if settings.intake_api_key else ""
    if not key:
        st.error("Private API authorization is unavailable.")
        return None
    session = ApiSession(key, demo_run=run)
    receipt = payload(request(session, "GET", f"/intake/{run}"), "Demo receipt unavailable")
    if (not receipt or receipt.get("run_id") != run or receipt.get("status") != "accepted"
            or (receipt.get("email") or {}).get("sha256") != expected):
        st.error("The selected demo run did not match the scan-cleared receipt and configured EML hash.")
        return None
    return session


def hosted_session():
    if not st.get_option("server.enableXsrfProtection") or not st.get_option("server.enableCORS"):
        st.error("Hosted access requires the configured browser protections.")
        return None
    try:
        origin = hosted_origin(st.secrets["frontend"]["api_origin"])
        st.secrets["auth"]["redirect_uri"]
    except (KeyError, ValueError, FileNotFoundError):
        st.info("Hosted access requires an approved identity provider and an authenticated API.")
        return None
    if not st.user.is_logged_in:
        st.button("Sign in", type="primary", on_click=st.login)
        return None
    issuer, subject = st.user.get("iss"), st.user.get("sub")
    if not issuer or not subject:
        st.error("The identity provider did not supply a stable user identity.")
        return None
    if st.session_state.get("hosted_identity") != (issuer, subject):
        st.session_state.clear()
        st.session_state.hosted_identity = (issuer, subject)
    credential = st.user.tokens.get("access")
    if not isinstance(credential, str) or not credential:
        st.error("The identity provider did not supply an API access token.")
        if st.button("Sign out"):
            st.logout()
        return None
    connection = ApiSession(credential, origin, hosted=True)
    response = request(connection, "GET", "/v1/session")
    if not response.is_success or not allows_workspace(response.json(), issuer, subject):
        st.error("The API did not confirm run-level authorization for this account.")
        if st.button("Sign out"):
            st.logout()
        return None
    return connection


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title(TITLE)
    try:
        mode = os.getenv("DOCINTEL_FRONTEND_MODE", "trusted")
        sessions = {"local": local_session, "hosted": hosted_session, "demo": demo_session,
                    "trusted": lambda: local_session(trusted=True)}
        if mode not in sessions:
            st.error("Frontend deployment mode is unavailable.")
            return
        token = sessions[mode]()
        if token is None:
            return
        if token.demo_run:
            st.sidebar.caption("Local demo · read-only")
        elif mode == "trusted":
            st.sidebar.caption("Trusted local workspace")
        elif st.sidebar.button("Sign out"):
            st.session_state.clear()
            if token.hosted:
                st.logout()
            st.rerun()
        with st.sidebar.expander("System status"):
            if st.button("Check API"):
                system_status(token)
        if "next_page" in st.session_state:
            navigate(st.session_state.pop("next_page"))
        if "navigation" not in st.session_state and st.query_params.get("run") and not token.demo_run:
            navigate("Process Email")
        page = st.sidebar.radio("Workspace", PAGES, key="navigation")
        if page == "Home":
            home(token)
        else:
            panels = {"Process Email": process_email, "AI Analysis": document_intelligence,
                      "Ask AI": ask_ai, "Document History": processing_history, "Evaluation": evaluation}
            panels[page](token)
    except (httpx.HTTPError, ValueError, OSError):
        st.error("The application could not complete this request.")


if __name__ == "__main__":
    main()
