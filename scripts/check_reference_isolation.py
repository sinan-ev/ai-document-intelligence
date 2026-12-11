"""Collect auditable Windows access evidence for a disposable synthetic sentinel."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


STAGES = {"storage", "chunks", "index", "retrieval", "planning-request", "reasoning-request", "verdict"}


def identity():
    if os.name != "nt":
        raise ValueError("This proof requires the target Windows runtime")
    row = next(csv.reader(subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True).splitlines()))
    sid = row[-1].strip()
    if not re.fullmatch(r"S-\d+(?:-\d+)+", sid):
        raise ValueError("Windows identity could not be verified")
    return sid


def context(path):
    if path.name != "synthetic-isolation-sentinel.txt":
        raise ValueError("Only a disposable synthetic sentinel can be used")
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
    return (runtime["path_sha256"] == evaluator["path_sha256"]
            and runtime["account_sid"] != evaluator["account_sid"]
            and runtime["read_access"] == "denied" and evaluator["read_access"] == "verified"
            and evaluator["marker_found"].keys() == STAGES
            and not any(evaluator["marker_found"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("runtime").add_argument("sentinel", type=Path)
    evaluator = sub.add_parser("evaluator")
    evaluator.add_argument("sentinel", type=Path)
    evaluator.add_argument("exports", type=Path, help="JSON object mapping stage names to private export paths")
    verify = sub.add_parser("verify")
    verify.add_argument("runtime", type=Path)
    verify.add_argument("evaluator", type=Path)
    args = parser.parse_args()
    if args.mode == "runtime":
        result = runtime_probe(args.sentinel)
        passed = result["read_access"] == "denied"
    elif args.mode == "evaluator":
        artifacts = json.loads(args.exports.read_text(encoding="utf-8"))
        result = evaluator_probe(args.sentinel, {key: Path(value) for key, value in artifacts.items()})
        passed = not any(result["marker_found"].values())
    else:
        passed = gate(json.loads(args.runtime.read_text(encoding="utf-8-sig")),
                      json.loads(args.evaluator.read_text(encoding="utf-8-sig")))
        result = {"pass": passed}
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
