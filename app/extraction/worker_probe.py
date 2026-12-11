"""Versioned readiness handshake with no access to document inputs."""

import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = {
    "paddle": ("numpy", "opencv-contrib-python", "PyMuPDF", "paddlepaddle", "paddleocr"),
    "docling": ("numpy", "opencv-python-headless", "torch", "docling", "rapidocr"),
}


def main():
    raw = sys.stdin.buffer.read(1025)
    try:
        request = json.loads(raw)
        worker = request["worker"]
        if len(raw) > 1024 or request != {"version": 1, "operation": "probe", "worker": worker}:
            return 2
        packages = {name: version(name) for name in PACKAGES[worker]}
    except (ValueError, TypeError, KeyError, PackageNotFoundError):
        return 2
    print(json.dumps({
        "version": 1, "worker": worker, "python": platform.python_version(),
        "prefix": sys.prefix, "packages": packages,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
