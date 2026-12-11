"""Stage the verified portable Windows CPU backend and official PaddleOCR-VL weights."""

from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from fetch_bge_reranker import fetch_ranged

ROOT = Path(__file__).resolve().parents[1] / ".cache/paddle-vl-scale"
REPOSITORY = "PaddlePaddle/PaddleOCR-VL-1.5-GGUF"
REVISION = "cc977c16989848c264d813ec1705cb181b7a21ee"
WEIGHTS = {
    "PaddleOCR-VL-1.5.gguf": (935768992, "299051d54faa065abc505cc39b8383ea338fd3020c775ea3e0ba514a7022328c"),
    "PaddleOCR-VL-1.5-mmproj.gguf": (881770496, "e7f1a72400fba517046f90d964e2fa0f4dac7781ee3b1bc5d2022f5f8cecbd87"),
}


def stage_binary():
    archive = ROOT / "llama-cpu.zip"
    if not archive.is_file():
        staged = archive.with_suffix(".pending")
        url = ("https://github.com/ggml-org/llama.cpp/releases/download/"
               "b13171/llama-b13171-bin-win-cpu-x64.zip")
        with urlopen(url, timeout=60) as response:
            data = response.read(25741204)
        if len(data) != 25741203:
            raise ValueError("Portable llama.cpp download size differs")
        staged.write_bytes(data)
        verify_archive(staged)
        staged.replace(archive)
    verify_archive(archive)
    with ZipFile(archive) as package:
        package.extractall(ROOT / "bin")


def verify_archive(path):
    with path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef":
            raise ValueError("Portable llama.cpp archive hash differs")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    stage_binary()
    for name, identity in WEIGHTS.items():
        fetch_ranged(ROOT / name.removesuffix(".gguf"), REPOSITORY, REVISION, name, identity)
