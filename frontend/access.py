"""Frontend-only connection configuration for local and hosted sessions."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import os
import re
import subprocess
from urllib.parse import urlsplit


LOCAL_API = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class ApiSession:
    token: str = field(repr=False)
    origin: str = LOCAL_API
    hosted: bool = False
    demo_run: str | None = None
    trusted: bool = False

    def permits(self, method, path):
        if self.demo_run is None:
            return True
        if self.hosted or self.origin != LOCAL_API or method != "GET":
            return False
        if path in {"/health", f"/intake/{self.demo_run}", f"/workflow/{self.demo_run}"}:
            return True
        document_path = re.escape(f"/workflow/{self.demo_run}/documents/")
        return bool(re.fullmatch(document_path + r"[0-9a-f-]{36}/[0-9a-f]{64}", path))


def browser_is_direct_loopback(address, port, headers, *, remote_ip, embedded):
    if address not in {"127.0.0.1", "::1"} or embedded or remote_ip not in {None, "::1", "127.0.0.1"}:
        return False
    host = f"{address if address == '127.0.0.1' else '[::1]'}:{port}"
    headers = {key.lower(): value for key, value in headers.items()}
    if any(key in {"forwarded", "x-real-ip", "via", "cf-connecting-ip", "true-client-ip"}
           or key.startswith(("x-forwarded-", "x-original-"))
           for key in headers):
        return False
    return (headers.get("host") == host and headers.get("origin") == f"http://{host}"
            and headers.get("sec-fetch-site") in {None, "same-origin"})


@lru_cache(maxsize=1)
def is_restricted_windows_runtime():
    if os.name != "nt" or not os.environ.get("SystemRoot"):
        return False
    executable = Path(os.environ["SystemRoot"]) / "System32" / "whoami.exe"
    try:
        account = subprocess.check_output([str(executable)], timeout=3, text=True).strip().casefold()
    except (OSError, subprocess.SubprocessError):
        return False
    host, separator, user = account.partition("\\")
    return bool(separator and host == os.environ.get("COMPUTERNAME", "").casefold() and user == "docintelruntime")


def hosted_origin(value):
    if not isinstance(value, str) or any(char.isspace() or char == "\\" for char in value):
        raise ValueError("Invalid API origin")
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or parsed.path not in ("", "/")
            or not parsed.hostname.isascii()):
        raise ValueError("The hosted API must use a standalone HTTPS origin")
    # Accessing port also validates malformed and out-of-range values.
    _ = parsed.port
    return f"https://{parsed.netloc}"


def allows_workspace(session, issuer, subject):
    return (isinstance(session, dict) and isinstance(issuer, str) and bool(issuer)
            and isinstance(subject, str) and bool(subject)
            and session.get("issuer") == issuer and session.get("subject") == subject
            and session.get("authorization") == "run-owner-v1")
