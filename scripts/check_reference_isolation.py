"""Collect auditable Windows access evidence for a disposable synthetic sentinel."""

import argparse
import codecs
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


STAGES = {"storage", "chunks", "index", "retrieval", "planning-request", "reasoning-request", "verdict"}
SENTINEL_NAME = "synthetic-isolation-sentinel.txt"


def load_json_object(path):
    """Read UTF-8 or BOM-marked Windows PowerShell UTF-16, with strict JSON."""
    def unique_fields(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("Non-JSON numeric constant")

    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        raise ValueError("Unsupported JSON encoding")
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    value = json.loads(data.decode(encoding), object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def sentinel_path(value):
    """Reject other filenames before starting services or attempting access."""
    path = Path(value)
    if path.name != SENTINEL_NAME:
        raise argparse.ArgumentTypeError(f"Use the disposable file named {SENTINEL_NAME}.")
    return path


def identity():
    if os.name != "nt":
        raise ValueError("This proof requires the target Windows runtime")
    row = next(csv.reader(subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True).splitlines()))
    sid = row[-1].strip()
    if not re.fullmatch(r"S-\d+(?:-\d+)+", sid):
        raise ValueError("Windows identity could not be verified")
    return sid


def context(path):
    path = sentinel_path(path)
    absolute = os.path.normcase(os.path.abspath(path))
    return {"account_sid": identity(), "path_sha256": hashlib.sha256(absolute.encode()).hexdigest()}


def runtime_probe(path):
    report = context(path)
    try:
        with path.open("rb"):
            pass  # Opening is sufficient. Never read a reference under the runtime identity.
    except PermissionError:
        report["read_access"] = "denied"
    except FileNotFoundError:
        report["read_access"] = "missing"
    else:
        report["read_access"] = "allowed"
    return report


def marker_present(path, marker):
    # A lexical index may lowercase the marker or split at underscores.
    nonce = marker.rsplit(b"_", 1)[-1]
    variants = (nonce, nonce.decode("ascii").encode("utf-16-le"))
    overlap = max(map(len, variants)) - 1
    tail = b""
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            data = (tail + block).lower()
            if any(value in data for value in variants):
                return True
            tail = data[-overlap:]
    return False


def evaluator_probe(path, artifacts):
    report = context(path)
    with path.open("rb") as source:
        marker = source.read(256).strip()
    if not re.fullmatch(rb"ASSESSMENT_TEST_SENTINEL_[0-9a-f]{64}", marker):
        raise ValueError("Invalid disposable sentinel")
    if artifacts.keys() != STAGES or len({item.resolve() for item in artifacts.values()}) != len(STAGES):
        raise ValueError("Provide a distinct export for every required stage")
    report["read_access"] = "verified"
    report["marker_found"] = {stage: marker_present(artifact, marker) for stage, artifact in artifacts.items()}
    return report


def gate(runtime, evaluator):
    if "reference_probe" in runtime:
        probe = runtime["reference_probe"]
        if (not isinstance(probe, dict) or runtime.get("pass") is not True
                or probe.get("account_sid") != runtime.get("account_sid")):
            return False
        runtime = probe
    markers = evaluator.get("marker_found")
    for report in (runtime, evaluator):
        sid, path = report.get("account_sid"), report.get("path_sha256")
        if (not isinstance(sid, str) or not re.fullmatch(r"S-\d+(?:-\d+)+", sid)
                or not isinstance(path, str) or not re.fullmatch(r"[0-9a-f]{64}", path)):
            return False
    return (runtime["path_sha256"] == evaluator["path_sha256"]
            and runtime["account_sid"] != evaluator["account_sid"]
            and runtime.get("read_access") == "denied" and evaluator.get("read_access") == "verified"
            and isinstance(markers, dict) and markers.keys() == STAGES
            and all(found is False for found in markers.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("runtime").add_argument("sentinel", type=sentinel_path)
    evaluator = sub.add_parser("evaluator")
    evaluator.add_argument("sentinel", type=sentinel_path)
    evaluator.add_argument("exports", type=Path, help="JSON object mapping stage names to private export paths")
    verify = sub.add_parser("verify")
    verify.add_argument("runtime", type=Path)
    verify.add_argument("evaluator", type=Path)
    args = parser.parse_args()
    if args.mode == "runtime":
        result = runtime_probe(args.sentinel)
        passed = result["read_access"] == "denied"
    elif args.mode == "evaluator":
        artifacts = load_json_object(args.exports)
        result = evaluator_probe(args.sentinel, {key: Path(value) for key, value in artifacts.items()})
        passed = not any(result["marker_found"].values())
    else:
        try:
            passed = gate(load_json_object(args.runtime), load_json_object(args.evaluator))
        except (OSError, ValueError):
            passed = False
        result = {"pass": passed}
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
