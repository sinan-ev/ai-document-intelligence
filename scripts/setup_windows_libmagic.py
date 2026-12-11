"""Provision pinned MSYS2 libmagic binaries in the active Windows virtualenv."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REPOSITORY = "https://mirror.msys2.org/mingw/mingw64"
PACKAGES = (
    (
        "libmagic-5.48-2", "a7a4844a3b234ed969c11b0f83922935305e90bd641119ddea7825232cf95949",
        ("bin/libmagic-1.dll", "share/misc/magic.mgc"),
    ),
    (
        "libsystre-1.0.2-3", "ea20a54127fe2a606ef0f2bef62b1abef77710840b661b832a933b4020bfe316",
        ("bin/libsystre-0.dll",),
    ),
    (
        "libtre-0.9.0-2", "c4051508d063258e1e02dd29615edb7d73c5c5f582ae42795fdd92e7ddce506b",
        ("bin/libtre-5.dll",),
    ),
    (
        "gettext-runtime-1.0-1", "be68d7f260633284b910c588c6d82ee304a81c8817a686d2cd9df83f872c27af",
        ("bin/libintl-8.dll",),
    ),
    (
        "libiconv-1.19.1-1", "50e915aa36fdbe6c84acc8954e939275609ba051cdb4eeeff3884453c28efde0",
        ("bin/libiconv-2.dll",),
    ),
)


def main() -> None:
    if sys.platform != "win32" or platform.machine().upper() != "AMD64":
        raise SystemExit("This provisioner requires Windows x64.")
    env = Path(sys.prefix).resolve()
    if env == Path(sys.base_prefix).resolve():
        raise SystemExit("Run with the project virtual environment interpreter.")

    tar = Path(os.environ["SystemRoot"]) / "System32" / "tar.exe"
    contents: dict[str, bytes] = {}
    with TemporaryDirectory(dir=env, prefix="libmagic-download-") as location:
        temporary = Path(location).resolve()
        if temporary.parent != env:
            raise RuntimeError("Unexpected temporary download directory.")
        for package, digest, members in PACKAGES:
            archive = temporary / f"mingw-w64-x86_64-{package}-any.pkg.tar.zst"
            with urlopen(f"{REPOSITORY}/{archive.name}", timeout=20) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"MSYS2 package checksum mismatch: {package}")
            archive.write_bytes(data)
            for member in members:
                contents[member] = subprocess.check_output([
                    str(tar), "-xOf", str(archive), f"mingw64/{member}"
                ])

    destination = env / "libmagic"
    for member, data in contents.items():
        path = destination / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    dll_dir = destination / "bin"
    database = destination / "share" / "misc" / "magic.mgc"
    os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    with os.add_dll_directory(str(dll_dir)):
        import magic

        detector = magic.Magic(mime=True, magic_file=str(database))
        if Path(magic.libmagic._name).resolve() != dll_dir / "libmagic-1.dll":
            raise RuntimeError("python-magic did not load the pinned DLL.")
        if detector.from_buffer(b"%PDF-1.7\n% synthetic signature\n") != "application/pdf":
            raise RuntimeError("libmagic MIME smoke test failed.")
        print(f"libmagic {magic.version()} identified the synthetic PDF signature.")


if __name__ == "__main__":
    main()
