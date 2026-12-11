from urllib.parse import quote

import httpx
import streamlit as st

TITLE = "Autonomous Business Document Intelligence System"

st.set_page_config(page_title=TITLE)
st.title(TITLE)


def display_verdict(verdict):
    st.subheader("Business verdict")
    st.text(verdict["objective"])
    st.caption(f"Verdict ID {verdict['verdict_id']} · {verdict['status'].replace('_', ' ')}")
    with st.expander("Applicable and superseded instructions"):
        for instruction in verdict["instructions"]:
            st.text(f"{instruction['status'].title()}: {instruction['request']}")
            st.json(instruction["citation"], expanded=False)
    for finding in verdict["findings"]:
        st.text(finding["objective"])
        if finding["status"] == "abstained":
            st.warning("Could not establish this from verified evidence.")
            st.text(finding["reason"].replace("_", " "))
        if finding.get("decision"):
            st.text(f"Documented decision: {finding['decision']}")
        for calculation in finding["calculations"]:
            value = " ".join(filter(None, (calculation["value"], calculation["currency"] or calculation["unit"])))
            st.text(f"{calculation['operation'].replace('_', ' ').title()}: {value}")
            if calculation.get("comparison"):
                st.text(f"Comparison: {calculation['comparison']}")
        with st.expander("Source citations and calculation operands"):
            st.json({"citations": finding["citations"], "calculations": finding["calculations"]}, expanded=False)
    with st.expander("Limitations and run evidence"):
        st.json({key: verdict[key] for key in ("limitations", "planning_uncertainties", "documents", "ai_audit")},
                expanded=False)


with st.form("eml_intake"):
    upload = st.file_uploader("Select an original EML file", type=["eml"])
    token = st.text_input("Local intake token", type="password")
    consent = st.checkbox("Authorize Groq to process the email conversation and selected evidence")
    submitted = st.form_submit_button("Generate business verdict")

if submitted:
    if upload is None or not token or not consent:
        st.error("Select an EML, enter the local intake token and authorize Groq processing.")
    else:
        try:
            upload.seek(0)
            with st.spinner("Scanning attachments and verifying the verdict"), httpx.Client(
                    timeout=httpx.Timeout(1800, connect=5), trust_env=False) as client:
                response = client.post(
                    "http://127.0.0.1:8000/workflow/eml",
                    params={"cloud_authorized": "true"},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "message/rfc822",
                        "Content-Length": str(upload.size),
                        "X-EML-Filename": quote(upload.name, safe=""),
                    },
                    content=iter(lambda: upload.read(64 * 1024), b""),
                )
            result = response.json()
            receipt = result.get("intake", result)
            if response.status_code == 201 and "verdict" in result:
                display_verdict(result["verdict"])
            elif response.status_code == 423:
                st.warning("The intake is held in quarantine. Its attachments are unavailable.")
            else:
                st.error(f"The workflow did not publish a verdict (HTTP {response.status_code}).")
            if "run_id" in receipt:
                st.caption(f"Run ID {receipt['run_id']}")
                with st.expander("Intake and scan receipt"):
                    st.json(receipt, expanded=False)
        except (httpx.HTTPError, ValueError):
            st.error("The local intake API did not return a usable response.")
