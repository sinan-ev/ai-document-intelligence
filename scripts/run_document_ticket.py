"""Submit an authorized EML to the existing loopback workflow in two stages."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

import httpx

from app.core.config import PROJECT_ROOT, load_settings


def persist(output, name, payload):
    path = output / name
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def response_payload(response):
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        return payload, True
    # Error bodies can contain private HTML, stack traces or proxy output.
    return {"status": "error", "reason": "invalid_http_response_body",
            "http_status": response.status_code}, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("intake", "resume", "readback"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--run-id", type=UUID)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    settings = load_settings()
    root = args.output.resolve()
    allowed_roots = (PROJECT_ROOT / ".cache", settings.evidence_dir)
    if not any(root != parent and root.is_relative_to(parent) for parent in allowed_roots):
        parser.error("Use a private subdirectory of runtime evidence storage or the workspace .cache.")
    if args.stage == "intake" and (not args.input or args.input.suffix.lower() != ".eml"):
        parser.error("Intake requires an original .eml path.")
    if args.stage != "intake" and args.run_id is None:
        parser.error("Resume and readback require the admitted run ID.")
    if args.stage == "resume" and not args.allow_cloud:
        parser.error("Resume requires explicit cloud authorization.")
    if not settings.intake_api_key:
        parser.error("Configure the intake API key in the local .env.")
    root.mkdir(parents=True, exist_ok=True)
    authorization = {"Authorization": f"Bearer {settings.intake_api_key.get_secret_value()}"}
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False,
                      timeout=httpx.Timeout(6 * 3600, connect=5)) as client:
        if args.stage == "intake":
            path = args.input
            with path.open("rb") as source:
                response = client.post("/intake/eml", content=iter(lambda: source.read(65536), b""),
                                       headers={**authorization, "Content-Type": "message/rfc822",
                                                "Content-Length": str(path.stat().st_size),
                                                "X-EML-Filename": quote(path.name, safe="")})
        elif args.stage == "resume":
            response = client.post(f"/workflow/{args.run_id}", headers=authorization,
                                   params={"cloud_authorized": "true"})
        else:
            response = client.get(f"/workflow/{args.run_id}", headers=authorization)
        payload, valid_body = response_payload(response)
        persist(root, f"{args.stage}-http-{response.status_code}.json", payload)
        print(f"HTTP {response.status_code} run {payload.get('run_id') or args.run_id or 'unavailable'}")
        return 0 if response.is_success and valid_body else 1


if __name__ == "__main__":
    raise SystemExit(main())
