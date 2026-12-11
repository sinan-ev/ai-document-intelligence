"""Report a candidate digest from Git-visible files and optionally verify staged assets."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CODE = {"app", "config", "evaluation", "frontend", "migrations", "requirements", "scripts", "tests"}
ROOT_FILES = {".dockerignore", ".env.example", ".gitignore", "AGENTS.md", "ARCHITECTURE.md",
              "ASSESSMENT_RUNBOOK.md", "compose.yaml", "PROGRESS.md", "PROJECT_CONTEXT.md", "README.md",
              "REQUIREMENTS.md"}
ASSETS = {".cache/bge-m3-model", ".cache/bge-reranker", ".cache/gpt-oss-tokenizer",
          ".cache/paddle-vl-scale", ".cache/phase2ca", ".cache/phase2ca-corrective"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def checksum(relative):
    intended = ROOT / relative
    actual = intended.resolve(strict=True)
    if not actual.is_relative_to(ROOT) or actual != intended or not actual.is_file():
        raise ValueError("Redirected or non-file inventory entry")
    with actual.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def candidate():
    head_before = git("rev-parse", "HEAD")
    status_args = ("status", "--porcelain=v1", "--untracked-files=all")
    dirty_before = bool(git(*status_args))
    names = set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode("utf-8").split("\0"))
    hashes = {}
    for name in sorted(names - {""}):
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts or relative.parts[:2] == ("tests", "references")
                or any(part.lower().startswith(".env") for part in relative.parts) and name != ".env.example"
                or (name not in ROOT_FILES and relative.parts[0] not in CODE)):
            raise ValueError("Git-visible file is outside the approved candidate paths")
        if (ROOT / relative).exists():
            hashes[name] = checksum(relative)
    encoded = json.dumps(hashes, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    head_after = git("rev-parse", "HEAD")
    return {"git_head": head_after.decode().strip(),
            "clean": head_before == head_after and not dirty_before and not git(*status_args),
            "tracked_snapshot_sha256": sha256(encoded).hexdigest(), "files": hashes}


def verify_assets(path):
    specification = json.loads(path.read_bytes())
    inventory = specification["model_files"]
    if not inventory:
        raise ValueError("Empty expected asset inventory")
    checked = {}
    for name, expected in inventory.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or "/".join(relative.parts[:2]) not in ASSETS:
            raise ValueError("Asset outside approved cache roots")
        actual = checksum(relative)
        if actual != expected["sha256"]:
            raise ValueError("An expected staged model or tool hash differs")
        checked[name] = actual
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--expected-assets", type=Path)
    args = parser.parse_args()
    try:
        report = candidate()
        if args.require_clean and not report["clean"]:
            raise ValueError("Candidate tree is dirty. Approve and commit the audited changes first.")
        if args.expected_assets:
            report["verified_assets"] = verify_assets(args.expected_assets)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(f"Candidate inventory failed: {type(error).__name__}"
                     + (f" ({error})" if isinstance(error, ValueError) else "."))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
