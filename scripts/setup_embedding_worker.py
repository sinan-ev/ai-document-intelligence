"""Install the approved model pins while retaining Docling's CPU Torch and Typer."""

import json
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-docling/Scripts/python.exe"
EXPECTED_TORCH = "5af9fb357790db09e62484b12032304f046c22c4b1895ca88c4cf5987ea369ca"


def main():
    evidence = subprocess.check_output([str(PYTHON), "-c", (
        "import importlib.metadata as m,json; d=m.distribution('torch');"
        "print(json.dumps([d.version,json.loads(d.read_text('direct_url.json'))]))"
    )], text=True)
    version, origin = json.loads(evidence)
    if version != "2.15.0+cpu" or origin.get("archive_info", {}).get("hashes", {}).get("sha256") != EXPECTED_TORCH:
        raise RuntimeError("Install and verify the Docling worker's pinned CPU Torch wheel first")
    typer = next(line for line in (ROOT / "requirements/docling-win-py312.lock").read_text().splitlines()
                 if line.startswith("typer=="))
    targets = []
    for line in (ROOT / "requirements/models-win-py312.lock").read_text().splitlines():
        if line.startswith("torch @"):
            line = f"torch=={version}"
        elif line.startswith("typer=="):
            line = typer
        elif line.startswith("-c "):
            line = "-c ../requirements/" + line.split(maxsplit=1)[1]
        targets.append(line)
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=cache, suffix=".lock", mode="w", encoding="ascii", delete=False) as handle:
        path = Path(handle.name)
        handle.write("\n".join(targets) + "\n")
    try:
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(path)], check=True)
        subprocess.run([str(PYTHON), "-m", "pip", "check"], check=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
