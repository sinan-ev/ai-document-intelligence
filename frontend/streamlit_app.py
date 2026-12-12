import json
import math
import os
import secrets
import time
from urllib.parse import quote

import httpx
import streamlit as st

from frontend.access import ApiSession, allows_workspace, hosted_origin

TITLE = "Autonomous Business Document Intelligence System"
PAGES = ("Home", "Process Email", "Document Intelligence", "Ask AI", "Processing History", "Evaluation")
STYLE = """
<style>
.stApp { background: linear-gradient(155deg, #eef7f4 0%, #f8f9fc 40%, #f3f5fa 100%); color: #172936; }
[data-testid="stSidebar"] { background: #15343c; }
[data-testid="stSidebar"] p { color: #edf9f6; }
[data-testid="stSidebar"] button p { color: #17323a; }
[data-testid="stHeader"] { background: transparent; }
div.block-container { max-width: 1220px; padding-top: 2.75rem; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #dfe9e8; border-radius: 14px;
  padding: 14px 18px; }
.di-hero { background: #123b42; color: #fff; border-radius: 22px; padding: 2.2rem 2.3rem; margin-bottom: 1.2rem; }
.di-hero h2 { color: #fff; font-size: clamp(1.65rem, 4vw, 2.4rem); margin: 0 0 .35rem; }
.di-hero p { color: #dbeee9; margin: 0; max-width: 44rem; }
</style>
"""
STAGES = {
    "queued": "Queued",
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
    headers = {**kwargs.pop("headers", {}), "Authorization": f"Bearer {token.token}"}
    with httpx.Client(base_url=token.origin, timeout=httpx.Timeout(120, connect=5),
                      trust_env=False, follow_redirects=False) as client:
        return client.request(method, path, headers=headers, **kwargs)


def payload(response, purpose):
    if response.is_success:
        return response.json()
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
        st.text(f"Attachment {index} · {attachment.get('detected_type') or 'Unverified type'} · "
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
        def title(index):
            citation = citations[index]
            location = f"Page {citation['page']}" if citation.get("page") else "Email or unlocated source"
            return f"{location} · {citation.get('quote') or citation['source_id']}"

        cite = citations[st.selectbox("Cited source", range(len(citations)), format_func=title,
                                      key=f"citation-{key}")]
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
        if not st.button("Preview original evidence", key=f"evidence-preview-{key}"):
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
        if detail.get("table_position") or any(detail["context"].values()):
            st.caption("Reconstructed table and source relationships")
            st.json({"position": detail["table_position"], "context": detail["context"]}, expanded=False)
        if detail.get("attributes") or detail.get("raw_readings"):
            st.caption("Recorded extraction readings and attributes")
            st.json({"attributes": detail["attributes"], "readings": detail["raw_readings"]}, expanded=False)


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


def display_finding(finding, token, run_id, documents, key):
    if finding.get("objective"):
        st.text(finding["objective"])
    st.caption(f"Verification status · {finding['status'].replace('_', ' ')}")
    if finding["status"] == "abstained":
        st.warning("Could not establish this from verified evidence.")
    if finding.get("reason"):
        st.text(finding["reason"].replace("_", " "))
    if finding.get("decision"):
        st.text(f"Documented decision: {finding['decision']}")
    if finding.get("answer"):
        st.text(finding["answer"])
    elif finding["status"] == "reported":
        for citation in finding["citations"]:
            if citation.get("quote"):
                st.text(citation["quote"])
    calculations = finding["calculations"]
    citations = finding["citations"]
    for index, calculation in enumerate(calculations):
        value = " ".join(filter(None, (calculation["value"], calculation["currency"] or calculation["unit"])))
        st.text(f"{calculation['operation'].replace('_', ' ').title()}: {value}")
        if calculation.get("comparison"):
            st.text(f"Comparison: {calculation['comparison']}")
        sources = calculation_sources(calculations, calculation)
        operand_citations = [cite for cite in citations if (cite["revision_id"], cite["source_id"]) in sources]
        display_evidence(token, run_id, documents, operand_citations, f"{key}-operand-{index}",
                         label="Calculation operand evidence")
    display_evidence(token, run_id, documents, citations, key,
                     label="Evidence explaining the abstention" if finding["status"] == "abstained" else "Claim evidence")
    with st.expander("Source citations and calculation operands"):
        st.json({"citations": finding["citations"], "calculations": finding["calculations"]}, expanded=False)


def display_verdict(verdict, token, run_id):
    st.subheader("Business verdict")
    st.text(verdict["objective"])
    st.caption(f"Executive summary · {verdict['status'].replace('_', ' ').capitalize()}")
    findings = verdict["findings"]
    answers = sum(item["status"] != "abstained" for item in findings)
    answer, abstention, limits = st.columns(3)
    answer.metric("Answered", answers)
    abstention.metric("Abstained", len(findings) - answers)
    limits.metric("Recorded limitations", len(verdict["limitations"]))
    with st.expander("Applicable and superseded instructions", expanded=True):
        for instruction in verdict["instructions"]:
            st.text(f"{instruction['status'].title()}: {instruction['request']}")
            st.json(instruction["citation"], expanded=False)
    st.subheader("Autonomous answers")
    documents = {document["revision_id"]: document for document in verdict["documents"]}
    for index, finding in enumerate(findings):
        display_finding(finding, token, run_id, documents, f"verdict-{verdict['verdict_id']}-{index}")
    if verdict["limitations"] or verdict["planning_uncertainties"]:
        st.warning("The verdict contains unresolved evidence or planning limitations.")
    with st.expander("Limitations and run evidence"):
        st.caption(f"Verdict ID {verdict['verdict_id']}")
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


def start(run_id, token):
    response = request(token, "POST", f"/workflow/{run_id}/start", params={"cloud_authorized": "true"})
    if payload(response, "Could not start the workflow") is not None:
        st.session_state.processing = True


@st.fragment(run_every="2s")
def progress(run_id, token):
    if (token.hosted and not st.user.is_logged_in) or (
            not token.hosted and time.time() >= st.session_state.get("access_until", 0)):
        st.rerun()
    try:
        status = payload(request(token, "GET", f"/workflow/{run_id}/progress"), "Progress unavailable")
        if status is None:
            return
        if status["status"] == "running":
            st.info(STAGES[status["stage"]])
            return
        st.session_state.processing = False
        st.session_state.workflow_notice = " · ".join(filter(None, (STAGES[status["stage"]], status.get("detail"))))
        if status["status"] == "complete":
            st.session_state.verdict = payload(request(token, "GET", f"/workflow/{run_id}"), "Verdict unavailable")
            st.session_state.active_review = run_id
        st.rerun()
    except (httpx.HTTPError, ValueError):
        st.error("The local API could not report progress.")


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


def home():
    st.markdown(
        '<section class="di-hero"><h2>From email to evidence-backed decisions</h2>'
        '<p>Review the conversation, follow the findings to their source, and see what the evidence can establish.</p>'
        '</section>', unsafe_allow_html=True)
    new, saved = st.columns(2)
    with new, st.container(border=True):
        st.subheader("Start a review")
        st.write("Choose an EML and approve cloud processing when you're ready.")
        st.button("Start a review", type="primary", on_click=navigate, args=("Process Email",))
    with saved, st.container(border=True):
        st.subheader("Revisit a review")
        st.write("Open a saved run to inspect its verdict, calculations and source pages.")
        st.button("Browse saved reviews", on_click=navigate, args=("Processing History",))


def process_email(token):
    st.header("Process Email")
    receipt = st.session_state.get("receipt")
    if receipt:
        display_receipt(receipt)
        if st.session_state.get("processing"):
            progress(receipt["run_id"], token)
            return
        if st.session_state.get("verdict"):
            st.success("The verdict is ready in Processing History.")
            st.button("View the verdict", on_click=navigate, args=("Processing History",))
        elif receipt["status"] == "accepted":
            st.info(st.session_state.get("workflow_notice") or STAGES["scan_cleared"])
            with st.form("resume_processing"):
                resume_consent = st.checkbox("Allow Groq to process this email and selected evidence to finish the review.")
                resume = st.form_submit_button("Resume processing")
            if resume:
                if resume_consent:
                    start(receipt["run_id"], token)
                    st.rerun()
                else:
                    st.warning("Confirm cloud processing before resuming.")
        st.divider()
    st.write("Upload the original email with its attachments. The review starts after you approve cloud processing.")
    with st.form("eml_intake", border=True):
        upload = st.file_uploader("Choose an EML file", type=["eml"])
        consent = st.checkbox("Allow Groq to process this email and selected evidence.")
        submitted = st.form_submit_button("Process Email", type="primary")
    if not submitted:
        return
    if upload is None or not consent:
        st.error("Choose an EML file and confirm cloud processing before continuing.")
        return
    st.session_state.verdict = None
    st.session_state.receipt = None
    st.session_state.workflow_notice = None
    upload.seek(0)
    with st.spinner("Uploading the email and scanning attachments"):
        response = request(token, "POST", "/intake/eml",
                           timeout=httpx.Timeout(1800, connect=5),
                           headers={"Content-Type": "message/rfc822", "Content-Length": str(upload.size),
                                    "X-EML-Filename": quote(upload.name, safe="")},
                           content=iter(lambda: upload.read(64 * 1024), b""))
    result = response.json()
    if "run_id" not in result:
        st.error(f"Intake failed (HTTP {response.status_code}).")
        return
    st.session_state.receipt = result
    if response.status_code == 201:
        existing = request(token, "GET", f"/workflow/{result['run_id']}")
        if existing.status_code == 404:
            start(result["run_id"], token)
        else:
            st.session_state.verdict = payload(existing, "Saved verdict unavailable")
    if st.session_state.get("verdict"):
        st.session_state.active_review = result["run_id"]
    if st.session_state.get("processing") or response.status_code != 201 or st.session_state.get("verdict"):
        st.rerun()


def select_review(token, page):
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
    items = {item["run_id"]: item for item in result["items"]}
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


def read_saved_verdict(token, run_id):
    response = request(token, "GET", f"/workflow/{run_id}")
    if response.status_code in {404, 423}:
        st.info("A verdict is unavailable for this review.")
        return None
    return payload(response, "Verdict unavailable")


def processing_history(token):
    st.header("Processing History")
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
        if st.button("Continue this review"):
            state = payload(request(token, "GET", f"/workflow/{run_id}/progress"), "Progress unavailable")
            st.session_state.receipt = receipt
            st.session_state.verdict = None
            st.session_state.processing = bool(state and state["status"] == "running")
            st.session_state.workflow_notice = None
            st.session_state.next_page = "Process Email"
            st.rerun()
        return
    verdict = payload(response, "Verdict unavailable")
    if verdict:
        display_verdict(verdict, token, run_id)
        st.button("Explore document evidence", type="primary", on_click=navigate, args=("Document Intelligence",))


def document_intelligence(token):
    st.header("Document Intelligence")
    run_id = select_review(token, "document")
    if run_id and (verdict := read_saved_verdict(token, run_id)):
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
    documents = {item["revision_id"]: item for item in verdict["documents"]}
    labels = {revision: f"Attachment {index}" for index, revision in enumerate(documents, 1)}
    revision = st.selectbox("Indexed document", list(documents), format_func=labels.get)
    binding = (run_id, verdict["verdict_id"], revision)
    if st.session_state.get("ask_binding") != binding:
        st.session_state.ask_binding = binding
        st.session_state.ask_turns = []
        st.session_state.ask_context = None
        st.session_state.ask_number = 0
    st.button("Open document evidence", on_click=navigate, args=("Document Intelligence",))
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
    audit = verdict.get("ai_audit", [])
    if audit:
        st.subheader("Provider usage")
        st.dataframe([{"Model": call.get("model"), "Status": call.get("http_status"),
                       "Tokens": (call.get("usage") or {}).get("total_tokens"),
                       "Estimated USD": call.get("estimated_usd")} for call in audit], hide_index=True)
    if verdict["limitations"] or verdict["planning_uncertainties"]:
        st.warning("This review has recorded evidence or planning limitations.")
        st.json({"limitations": verdict["limitations"], "planning_uncertainties": verdict["planning_uncertainties"]},
                expanded=False)
    st.caption("Independent accuracy scores are produced offline by the evaluator. This view shows execution evidence.")
    download("Download execution evidence", {"documents": documents, "duration_ms": duration, "ai_audit": audit,
             "limitations": verdict["limitations"], "planning_uncertainties": verdict["planning_uncertainties"]},
             "execution-evidence.json", "evaluation-download")


def system_status(token):
    health = payload(request(token, "GET", "/health"), "API unavailable")
    if health and health["status"] == "ok":
        st.success("API reachable")


def local_session():
    from app.core.browser_access import private_listener
    from app.core.config import load_settings
    from app.core.exceptions import PipelineError

    if not private_listener(st.get_option("server.address"), st.get_option("server.enableXsrfProtection"),
                            st.get_option("server.enableCORS")):
        st.error("Start Streamlit on the private loopback address using the documented command.")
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
    return ApiSession(key) if browser_access(settings, key) else None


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
        mode = os.getenv("DOCINTEL_FRONTEND_MODE", "local")
        sessions = {"local": local_session, "hosted": hosted_session}
        if mode not in sessions:
            st.error("Frontend deployment mode is unavailable.")
            return
        token = sessions[mode]()
        if token is None:
            return
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            if token.hosted:
                st.logout()
            st.rerun()
        with st.sidebar.expander("System status"):
            if st.button("Check API"):
                system_status(token)
        if "next_page" in st.session_state:
            navigate(st.session_state.pop("next_page"))
        page = st.sidebar.radio("Workspace", PAGES, key="navigation")
        if page == "Home":
            home()
        else:
            panels = {"Process Email": process_email, "Document Intelligence": document_intelligence,
                      "Ask AI": ask_ai, "Processing History": processing_history, "Evaluation": evaluation}
            panels[page](token)
    except (httpx.HTTPError, ValueError, OSError):
        st.error("The application could not complete this request.")


if __name__ == "__main__":
    main()
