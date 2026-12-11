"""Identify the type of a scan-cleared payload with the selected libmagic binding."""

import importlib
import os
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def mime_detector():
    if sys.platform != "win32":
        return importlib.import_module("magic").Magic(mime=True)

    native = Path(sys.prefix).resolve() / "libmagic"
    dll_dir = native / "bin"
    original = os.environ.get("PATH")
    os.environ["PATH"] = os.pathsep.join((str(dll_dir), original or ""))
    try:
        with os.add_dll_directory(str(dll_dir)):
            magic = importlib.import_module("magic")
            if Path(magic.libmagic._name).resolve() != dll_dir / "libmagic-1.dll":
                raise OSError("Expected the project-local libmagic DLL")
            return magic.Magic(
                mime=True, magic_file=str(native / "share" / "misc" / "magic.mgc"),
            )
    finally:
        if original is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original
