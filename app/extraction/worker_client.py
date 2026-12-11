"""Run the fixed local readiness worker without forwarding application configuration."""

import json
import os
from pathlib import Path
import subprocess

from app.core.config import PROJECT_ROOT
from app.extraction.worker_probe import PACKAGES


class WorkerProbeError(RuntimeError):
    pass


def probe_worker(worker: str, timeout: float = 15) -> dict:
    if worker not in PACKAGES:
        raise WorkerProbeError("unknown_worker")
    prefix = PROJECT_ROOT / f".venv-{worker}"
    request = {"version": 1, "operation": "probe", "worker": worker}
    environment = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP") if key in os.environ}
    try:
        result = subprocess.run(
            [str(prefix / "Scripts" / "python.exe"), "-I", str(Path(__file__).with_name("worker_probe.py"))],
            input=json.dumps(request).encode("ascii"), capture_output=True, cwd=prefix,
            env=environment, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        raise WorkerProbeError("worker_timeout") from None
    except OSError:
        raise WorkerProbeError("worker_launch_failed") from None
    if result.returncode:
        raise WorkerProbeError("worker_nonzero_exit")
    try:
        if len(result.stdout) > 4096:
            raise ValueError
        payload = json.loads(result.stdout)
        if (
            set(payload) != {"version", "worker", "python", "prefix", "packages"}
            or type(payload["version"]) is not int or payload["version"] != 1
            or payload["worker"] != worker
            or not payload["python"].startswith("3.12.")
            or Path(payload["prefix"]).resolve() != prefix.resolve()
            or not isinstance(payload["packages"], dict)
            or payload["packages"].keys() != set(PACKAGES[worker])
            or not all(isinstance(value, str) and value for value in payload["packages"].values())
        ):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        raise WorkerProbeError("worker_invalid_response") from None
    return payload
