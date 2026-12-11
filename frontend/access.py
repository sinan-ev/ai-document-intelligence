"""Frontend-only connection configuration for local and hosted sessions."""

from dataclasses import dataclass, field
from urllib.parse import urlsplit


LOCAL_API = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class ApiSession:
    token: str = field(repr=False)
    origin: str = LOCAL_API
    hosted: bool = False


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
