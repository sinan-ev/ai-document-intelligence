"""Approve a loopback browser session from a trusted local operator terminal."""

import argparse
from hashlib import sha256
import hmac
from pathlib import Path
import re
import time
from tempfile import NamedTemporaryFile

from app.core.config import load_settings
from app.core.exceptions import StorageError
from app.storage.intake import check_path


APPROVAL_SECONDS = 120
CHALLENGE_SECONDS = 300
SESSION_SECONDS = 3600


def private_listener(address, xsrf, cors):
    return address in {"127.0.0.1", "::1"} and xsrf is True and cors is True


def _signature(key, scope):
    return hmac.new(key.encode("utf-8"), scope.encode("ascii"), sha256).hexdigest()


def credential_stamp(key):
    return _signature(key, "docintel-browser-session-v1")


def approval_path(data_dir, code):
    if not re.fullmatch(r"[0-9a-f]{32}", code):
        raise ValueError("Invalid browser request ID")
    path = data_dir / "browser-access" / (code + ".grant")
    check_path(path)
    return path


def approve(data_dir, key, code, *, now):
    path = approval_path(data_dir, code)
    path.parent.mkdir(exist_ok=True, parents=True)
    expires = int(now) + APPROVAL_SECONDS
    signature = _signature(key, f"docintel-browser-approval-v1:{code}:{expires}")
    with NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False) as handle:
        handle.write(f"{expires}.{signature}")
        temporary = Path(handle.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def redeem(data_dir, key, code, *, now):
    path = approval_path(data_dir, code)
    try:
        with path.open("rb") as grant:
            data = grant.read(100)
        match = re.fullmatch(rb"([0-9]{1,12})\.([0-9a-f]{64})", data)
        if not match:
            return False
        expires = int(match[1])
        valid = (now < expires <= now + APPROVAL_SECONDS
                 and hmac.compare_digest(match[2].decode("ascii"),
                                         _signature(key, f"docintel-browser-approval-v1:{code}:{expires}")))
        if valid:
            path.unlink()
        return valid
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["approve"])
    parser.add_argument("request_id")
    args = parser.parse_args()
    settings = load_settings()
    if not settings.intake_api_key or not settings.intake_api_key.get_secret_value():
        parser.error("Private intake authorization is unavailable.")
    try:
        approve(settings.data_dir, settings.intake_api_key.get_secret_value(), args.request_id, now=time.time())
    except (OSError, ValueError, StorageError):
        parser.error("Request ID or private approval storage is invalid.")
    print("Browser request approved. Confirm it in the same browser tab.")


if __name__ == "__main__":
    main()
