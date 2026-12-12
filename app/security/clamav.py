"""Bounded INSTREAM client for the local ClamAV daemon."""

import re
import socket
from app.core.performance import measured, record
import struct
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from time import monotonic
from typing import BinaryIO

from app.schemas.intake import Integrity, ScannerIdentity, ScanResult, ScanVerdict

CHUNK_SIZE = 64 * 1024
MAX_REPLY_SIZE = 4096


class ScannerProtocolError(Exception):
    """The daemon could not provide a trustworthy verdict."""


def receive_reply(connection: socket.socket, deadline: float) -> str:
    reply = bytearray()
    while len(reply) < MAX_REPLY_SIZE:
        set_timeout(connection, deadline)
        chunk = connection.recv(min(MAX_REPLY_SIZE - len(reply), 1024))
        if not chunk:
            break
        reply.extend(chunk)
        if b"\0" in chunk:
            response, _, remainder = reply.partition(b"\0")
            if remainder:
                break
            return response.decode("ascii", errors="strict")
    raise ScannerProtocolError


def set_timeout(connection: socket.socket, deadline: float) -> None:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    connection.settimeout(remaining)


class ClamAV:
    def __init__(self, host: str, port: int, timeout: float, max_signature_age_hours: float):
        self.address = (host, port)
        self.timeout = timeout
        self.max_signature_age = timedelta(hours=max_signature_age_hours)

    def _connect(self, deadline: float) -> socket.socket:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        return socket.create_connection(self.address, timeout=remaining)

    def _command(self, command: bytes, deadline: float) -> str:
        with self._connect(deadline) as connection:
            set_timeout(connection, deadline)
            connection.sendall(command)
            return receive_reply(connection, deadline)

    def readiness(self, deadline: float | None = None) -> ScannerIdentity:
        if deadline is None:
            deadline = monotonic() + self.timeout
        if self._command(b"zPING\0", deadline) != "PONG":
            raise ScannerProtocolError
        version = self._command(b"zVERSION\0", deadline)
        match = re.fullmatch(r"ClamAV ([\w.+-]{1,40})/(\d{1,12})/(.+)", version, re.ASCII)
        if match is None or int(match[2]) <= 0:
            raise ScannerProtocolError
        try:
            timestamp = datetime.strptime(match[3], "%a %b %d %H:%M:%S %Y").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            raise ScannerProtocolError from None
        age = datetime.now(timezone.utc) - timestamp
        if age > self.max_signature_age or age < -timedelta(hours=1):
            raise ScannerProtocolError
        return ScannerIdentity(
            engine_version=match[1], database_version=int(match[2]), database_timestamp=timestamp,
        )

    @measured(2, "scan")
    def scan(self, source: BinaryIO, integrity: Integrity) -> ScanResult:
        record("scan_calls")
        record("scan_input_bytes", integrity.size_bytes)
        deadline = monotonic() + self.timeout
        scanner = None
        try:
            scanner = self.readiness(deadline)
            with self._connect(deadline) as connection:
                set_timeout(connection, deadline)
                connection.sendall(b"zINSTREAM\0")
                digest = sha256()
                size = 0
                while block := source.read(CHUNK_SIZE):
                    size += len(block)
                    if size > integrity.size_bytes:
                        return ScanResult(
                            verdict=ScanVerdict.UNVERIFIED, reason="integrity_mismatch",
                            scanner=scanner,
                        )
                    digest.update(block)
                    set_timeout(connection, deadline)
                    connection.sendall(struct.pack("!I", len(block)) + block)
                if size != integrity.size_bytes or digest.hexdigest() != integrity.sha256:
                    return ScanResult(
                        verdict=ScanVerdict.UNVERIFIED, reason="integrity_mismatch", scanner=scanner,
                    )
                set_timeout(connection, deadline)
                connection.sendall(b"\0\0\0\0")
                reply = receive_reply(connection, deadline)
        except TimeoutError:
            reason = "scan_timeout"
        except (OSError, EOFError):
            reason = "scanner_unavailable" if scanner is None else "scan_io_error"
        except (ScannerProtocolError, UnicodeError):
            reason = "scanner_not_ready" if scanner is None else "invalid_scan_response"
        else:
            if reply == "stream: OK":
                return ScanResult(verdict=ScanVerdict.CLEAN, scanner=scanner)
            signature = re.fullmatch(r"stream: ([A-Za-z0-9_.+\-]{1,140}) FOUND", reply)
            if signature:
                if signature[1].startswith("Heuristics.Limits.Exceeded"):
                    reason = "scanner_limit"
                elif signature[1].startswith("Heuristics.Encrypted"):
                    reason = "encrypted_content"
                else:
                    return ScanResult(
                        verdict=ScanVerdict.INFECTED, reason="malware_detected",
                        scanner=scanner, signature=signature[1],
                    )
            else:
                reason = "scanner_limit" if "size limit exceeded" in reply.lower() else "scan_error"
        return ScanResult(verdict=ScanVerdict.UNVERIFIED, reason=reason, scanner=scanner)
