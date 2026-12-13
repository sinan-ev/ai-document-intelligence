# Streamlit deployment

The local assessment launch remains in the [README](../README.md). Hosted mode needs only the frontend, a configured OIDC provider and an approved HTTPS FastAPI origin. The Windows worker environments, private configuration, Groq key, model weights, databases and evaluator files belong to their existing separate runtimes.

The read-only `demo` mode is reserved for direct loopback access to one approved saved synthetic review. The interactive `trusted` mode is restricted to direct loopback browser connections. Keep these modes off public deployments, proxies and tunnels. Hosted mode always requires OIDC and the backend run-owner authorization contract.

## Community Cloud setup

Use Python 3.12, the entry point `frontend/streamlit_app.py` and the sibling `requirements.txt`. Provision a private deployment source containing only approved frontend files. Configure secrets in the platform's secret manager. The following names describe the contract and use placeholders:

```toml
DOCINTEL_FRONTEND_MODE = "hosted"

[frontend]
api_origin = "https://api.example.invalid"

[auth]
redirect_uri = "https://review.example.invalid/oauth2callback"
cookie_secret = "<private random cookie secret>"
client_id = "<approved provider client ID>"
client_secret = "<private provider client secret>"
server_metadata_url = "<approved issuer metadata URL>"
expose_tokens = ["access"]
```

Configure the provider to issue a short-lived access token for the FastAPI audience. Hosted requests use that token server-side and refuse redirects. There is no shared intake API key in hosted settings.

## Release gates

- Implement the hosted authorization contract in FastAPI or its verified authentication boundary. Authenticated `GET /v1/session` must return the validated `issuer` and `subject` plus `authorization: "run-owner-v1"` only when object-level authorization is enforced. The current backend lacks this contract, so the hosted workspace stays closed. Keep loopback and existing bearer authorization for the local assessment service.
- Have the backend verify issuer, audience, signature and expiry on every hosted request. Assign run ownership at intake and enforce it on history, resume, progress, verdict, document, preview and download routes. Verify cross-account reads are denied even with a known run ID. Include logout, expiry, replay and copied media/download URL checks. Validate the whole frontend delivery path, including files served by Streamlit. Never mount evaluator references or grant the frontend evaluator rights.
- Approve document handling for the hosting provider before enabling upload. Streamlit stages uploads and may buffer previews and downloads. Size and load-test concurrent sessions, upload limits, network timeouts, restart behavior and document retention. The frontend requires no OCR, model or database workloads. Keep scan, CPU inference and indexing on the backend. Prior isolated synthetic peaks were about 1.9 GB for the visual server and 3.0 GB for reranking. These are measured worker peaks, with full deployment capacity still to be tested.

## Follow-up questions

Ask AI calls `POST /workflow/{run_id}/questions` with the saved verdict ID, committed revision ID, question, explicit cloud consent and an optional signed context returned by the previous turn. The endpoint checks the run, verdict and attachment integrity before planning, then searches the existing index. It returns literal citations, verified calculations or abstention. It performs no extraction, chunking or index writes. The initial verdict remains intact.

The current interface scopes a conversation to one saved PDF revision. It keeps up to four recent turns in the Streamlit session and carries a bounded server-signed context for up to one hour. The context is readable by its holder, so treat it as private evidence and exclude it from logs and caches. Hosted release requires binding context to the validated individual identity as well as the run, and enforcing run authorization on every question and preview request. The local gate retains its existing shared authorized workspace. Load-test per-user quotas and single-worker contention before hosted use. Live Groq follow-up validation requires approval.

The current frontend queues review through `POST /workflow/eml?background=true&cloud_authorized=true` and follows the returned run ID through the authenticated progress endpoint. Hosted backends must apply the same run-owner checks to progress as to review reads. A refresh restores progress from the run URL. Resuming a stopped run requires a new explicit action and uses the existing verified receipt and checkpoints. Independent evaluation remains separate from the user workflow.
