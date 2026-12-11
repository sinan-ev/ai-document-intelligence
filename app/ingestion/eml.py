"""Parse bounded EML input without interpreting document content."""

import base64
import binascii
import re
from itertools import groupby
from email import policy
from email.message import EmailMessage
from email.parser import BytesFeedParser
from email.utils import parsedate_to_datetime
from pathlib import PureWindowsPath
from io import BytesIO
from typing import BinaryIO, Callable

from app.core.config import Settings
from app.core.exceptions import IngestionError
from app.schemas.intake import Attachment, IntakeManifest, MimePart

CHUNK_SIZE = 64 * 1024
SINGLE_HEADERS = (
    "From", "Sender", "Date", "Subject", "Message-ID", "To", "Cc", "Bcc",
    "MIME-Version", "Content-Type", "Content-Transfer-Encoding", "Content-Disposition",
)
BODY_TYPES = {"text/plain", "text/html"}


class InvalidEmail(IngestionError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def valid_filename(name: str) -> bool:
    return (
        bool(name)
        and len(name) <= 255
        and name not in {".", ".."}
        and not name.endswith((".", " "))
        and not any(c in '/\\:<>|?*"' or ord(c) < 32 or ord(c) == 127 for c in name)
        and not PureWindowsPath(name).is_reserved()
    )


def display_text(value: str) -> str:
    return value.encode("utf-8", errors="replace").decode("utf-8")


def parse_message(source: BinaryIO) -> EmailMessage:
    # Validate each visited part. Encoded rfc822 placeholders made by the
    # stdlib are replaced with a parse of the actual decoded wire bytes.
    parser = BytesFeedParser(policy=policy.default)
    while block := source.read(CHUNK_SIZE):
        parser.feed(block)
    return parser.close()


def decode_leaf(part: EmailMessage, encoding: str | None) -> bytes:
    if encoding == "base64":
        try:
            wire = part.get_payload().encode("ascii")
            return base64.b64decode(re.sub(rb"[\r\n\t ]", b"", wire), validate=True)
        except (binascii.Error, UnicodeError, TypeError):
            raise InvalidEmail("invalid_base64") from None
    if encoding == "quoted-printable":
        wire = part.get_payload()
        if not wire.isascii() or re.search(r"=(?![0-9A-Fa-f]{2}|\r?\n)", wire):
            raise InvalidEmail("invalid_quoted_printable")
    elif encoding not in {None, "7bit", "8bit", "binary"}:
        raise InvalidEmail("unsupported_transfer_encoding")
    data = part.get_payload(decode=True)
    if data is None or part.defects:
        raise InvalidEmail("invalid_mime_payload")
    if encoding == "7bit" and not data.isascii():
        raise InvalidEmail("invalid_7bit_payload")
    return data


def wire_body(raw: bytes) -> bytes:
    separator = re.search(rb"\r?\n\r?\n", raw)
    if separator is None:
        raise InvalidEmail("missing_mime_header_separator")
    return raw[separator.end():]


def multipart_wire_children(raw: bytes, boundary: str | None) -> list[bytes]:
    if not boundary or not boundary.isascii():
        raise InvalidEmail("invalid_mime_boundary")
    body = wire_body(raw)
    markers = re.compile(
        rb"(?m)^--" + re.escape(boundary.encode("ascii")) + rb"(--)?[ \t]*(?:\r?\n|\Z)"
    )
    start = None
    children = []
    for marker in markers.finditer(body):
        if start is not None:
            # The line break preceding a boundary belongs to the delimiter.
            child = body[start:marker.start()].removesuffix(b"\n").removesuffix(b"\r")
            children.append(child)
        if marker[1]:
            return children
        start = marker.end()
    raise InvalidEmail("missing_closing_mime_boundary")


def parse_into(
    source: BinaryIO,
    manifest: IntakeManifest,
    settings: Settings,
    save_attachment: Callable[[bytes, str | None, tuple[int, ...], str], Attachment],
) -> None:
    raw = source.read(settings.max_email_bytes + 1)
    if len(raw) > settings.max_email_bytes:
        raise InvalidEmail("email_size_exceeded")
    root = parse_message(BytesIO(raw))
    if root["From"] is None or root["Date"] is None:
        raise InvalidEmail("missing_required_header")
    if not root["From"].addresses or root["Date"].datetime is None:
        raise InvalidEmail("invalid_required_header")

    for name, value in root.items():
        manifest.headers.append((name, display_text(str(value))))

    stack = [(root, (), raw)]
    nested_paths = []
    decoded_total = 0

    def acquire(data, name, path, content_type):
        nonlocal decoded_total
        if len(manifest.attachments) >= settings.max_attachments:
            raise InvalidEmail("attachment_count_exceeded")
        decoded_total += len(data)
        if len(data) > settings.max_attachment_bytes or decoded_total > settings.max_email_bytes:
            raise InvalidEmail("attachment_size_exceeded")
        manifest.attachments.append(save_attachment(data, name, path, content_type))

    while stack:
        part, path, wire = stack.pop()
        if len(path) >= settings.max_mime_depth or len(manifest.mime_parts) >= settings.max_mime_parts:
            raise InvalidEmail("mime_limits_exceeded")
        if part.defects or any(len(part.get_all(name, [])) > 1 for name in SINGLE_HEADERS):
            raise InvalidEmail("invalid_mime_headers")
        if any(getattr(header, "defects", ()) for _, header in part.items()):
            raise InvalidEmail("invalid_mime_headers")

        name = part.get_filename()
        if name is not None and not valid_filename(name):
            raise InvalidEmail("unsafe_attachment_filename")
        content_type = part.get_content_type()
        disposition = part.get_content_disposition()
        cte = part.get("Content-Transfer-Encoding")
        encoding = str(cte).strip().lower() if cte is not None else None
        record = MimePart(
            path=path, content_type=content_type, disposition=disposition,
            transfer_encoding=encoding,
        )
        if path == () or (path[:-1] in nested_paths and path[-1] == 1):
            record.message_headers = [(field, display_text(str(value))) for field, value in part.items()]
        manifest.mime_parts.append(record)
        if content_type == "message/rfc822" or (
            name is not None and name.lower().endswith(".eml") and not part.is_multipart()
        ):
            if part.is_multipart():
                data = wire_body(wire)
                if encoding == "base64":
                    try:
                        data = base64.b64decode(re.sub(rb"[\r\n\t ]", b"", data), validate=True)
                    except binascii.Error:
                        raise InvalidEmail("invalid_base64") from None
                elif encoding not in {None, "7bit", "8bit", "binary"}:
                    raise InvalidEmail("unsupported_compound_attachment")
                if encoding == "7bit" and not data.isascii():
                    raise InvalidEmail("invalid_7bit_payload")
            else:
                data = decode_leaf(part, encoding)
            acquire(data, name, path, content_type)
            nested = parse_message(BytesIO(data))
            if nested["From"] is None:
                raise InvalidEmail("invalid_nested_email")
            nested_paths.append(path)
            stack.append((nested, path + (1,), data))
            continue
        if part.is_multipart():
            if (
                part.get_content_maintype() != "multipart"
                or name is not None or disposition == "attachment"
                or encoding not in {None, "7bit", "8bit", "binary"}
            ):
                # The stdlib yields parsed child objects, not intact compound attachment bytes.
                raise InvalidEmail("unsupported_compound_attachment")
            children = list(part.iter_parts())
            wires = multipart_wire_children(wire, part.get_boundary())
            if len(wires) != len(children):
                raise InvalidEmail("inconsistent_mime_boundaries")
            if not children:
                raise InvalidEmail("empty_multipart")
            if len(manifest.mime_parts) + len(stack) + len(children) > settings.max_mime_parts:
                raise InvalidEmail("mime_limits_exceeded")
            stack.extend(
                (children[index], path + (index + 1,), wires[index])
                for index in reversed(range(len(children)))
            )
            continue

        data = decode_leaf(part, encoding)
        if content_type in BODY_TYPES and disposition != "attachment" and name is None:
            charset = part.get_content_charset() or "ascii"
            try:
                record.body_text = display_text(data.decode(charset, errors="replace"))
            except (LookupError, TypeError):
                raise InvalidEmail("invalid_body_charset") from None
            if content_type == "text/plain":
                history = "current"
                lines = []
                for line in record.body_text.splitlines(keepends=True):
                    marker = line.strip().strip("- ").casefold()
                    if marker == "original message":
                        history = "quoted_history"
                    elif marker in {"forwarded message", "begin forwarded message:"}:
                        history = "forwarded_history"
                    lines.append(("quoted_history" if line.lstrip().startswith(">") else history, line))
                for kind, group in groupby(lines, key=lambda item: item[0]):
                    text = "".join(line for _, line in group)
                    observed = re.findall(r"^(?:Sent|Date):[ \t]*([^\r\n]+)", text, re.M)
                    chronology = None
                    if kind != "current" and len(observed) == 1:
                        try:
                            quoted_date = parsedate_to_datetime(observed[0])
                            current_date = root["Date"].datetime
                            if quoted_date.tzinfo is not None and current_date.tzinfo is not None:
                                chronology = (
                                    "earlier" if quoted_date < current_date
                                    else "later" if quoted_date > current_date else "same_time"
                                )
                        except (ValueError, TypeError, OverflowError):
                            pass
                    manifest.conversation_segments.append({
                        "mime_path": path, "kind": kind, "text": text,
                        "message_boundary": "uncertain" if kind != "current" else "body_region",
                        "observed_date_headers": observed if kind != "current" else [],
                        "observed_date_relative_to_envelope": chronology,
                    })
        else:
            acquire(data, name, path, content_type)
    for path in nested_paths:
        if not any(item.mime_path[:len(path)] == path and item.mime_path != path for item in manifest.attachments):
            raise InvalidEmail("unsupported_compound_attachment")
