"""Check target Windows runtime access without browsing or grading documents."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

from sqlalchemy import text

from app.core.config import PROJECT_ROOT, Settings
from app.indexing.graph import open_graph
from app.main import create_app
from app.security.clamav import ClamAV
from app.storage.postgres import open_engine
from scripts.check_reference_isolation import identity, runtime_probe, sentinel_path


MODEL_PREFIXES = (
    ".cache/bge-m3-model/", ".cache/bge-reranker/", ".cache/paddle-vl-scale/bin/",
    ".cache/paddle-vl-scale/PaddleOCR-", ".cache/phase2ca/", ".cache/phase2ca-corrective/distributions/tesseract/",
    ".cache/gpt-oss-tokenizer/",
)


def check_models():
    manifest = json.loads((PROJECT_ROOT / ".cache/assessment-preflight.json").read_text(encoding="utf-8"))
    paths = set(manifest["model_files"])
    if not paths or not all(any(path.startswith(prefix) for path in paths) for prefix in MODEL_PREFIXES):
        raise ValueError("Incomplete model inventory")
    for name in sorted(paths):
        path = (PROJECT_ROOT / name).resolve()
        if not path.is_relative_to(PROJECT_ROOT) or not path.relative_to(PROJECT_ROOT).as_posix().startswith(MODEL_PREFIXES):
            raise ValueError("Unexpected model inventory path")
        with path.open("rb") as stream:
            if not stream.read(1):
                raise ValueError("Empty model artifact")
    return len(paths)


def check_worker(name):
    interpreter = PROJECT_ROOT / f".venv-{name}/Scripts/python.exe"
    request = {"version": 1, "operation": "probe", "worker": name}
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "TEMP", "TMP", "USERPROFILE") if key in os.environ}
    output = subprocess.run([str(interpreter), "-I", str(PROJECT_ROOT / "app/extraction/worker_probe.py")],
                            input=json.dumps(request).encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=env, timeout=30, check=True)
    result = json.loads(output.stdout)
    if result["worker"] != name or not result["packages"]:
        raise ValueError("Unexpected worker response")
    return {"python": result["python"], "packages": result["packages"]}


def check_writable(settings):
    for path in (settings.originals_dir, settings.quarantine_dir, settings.processed_dir,
                 settings.manifests_dir, settings.evidence_dir):
        path.mkdir(parents=True, exist_ok=True)
        with TemporaryFile(dir=path) as probe:
            probe.write(b"synthetic runtime access probe")
    return True


def check_application(settings):
    import httpx

    if not settings.intake_api_key or not settings.groq_api_key:
        raise ValueError("Runtime settings are incomplete")

    async def probe():
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                return (await client.get("/health")).status_code == 200

    return asyncio.run(probe())


def check_postgres(settings):
    engine = open_engine(settings)
    try:
        with engine.connect() as db:
            return db.execute(text("select 1")).scalar_one() == 1
    finally:
        engine.dispose()


def check_graph(settings):
    with open_graph(settings) as driver, driver.session(database="neo4j") as session:
        return session.run("RETURN 1 AS ok").single()["ok"] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentinel", type=sentinel_path, required=True)
    parser.add_argument("--probe-data", type=Path, help="Optional disposable storage root for a smoke run")
    args = parser.parse_args()
    settings = Settings(**({"data_dir": args.probe_data} if args.probe_data else {}))
    checks = {
        "application_and_private_configuration": lambda: check_application(settings),
        "application_storage_writable": lambda: check_writable(settings),
        "staged_model_files_readable": check_models,
        "paddle_worker": lambda: check_worker("paddle"),
        "docling_worker": lambda: check_worker("docling"),
        "postgresql": lambda: check_postgres(settings),
        "neo4j": lambda: check_graph(settings),
        "clamav": lambda: ClamAV(settings.clamav_host, settings.clamav_port, settings.clamav_timeout_seconds,
                                 settings.clamav_max_signature_age_hours).readiness().engine_version,
    }
    results = {}
    for name, action in checks.items():
        try:
            result = action()
            results[name] = {"pass": bool(result), "evidence": result}
        except Exception as exc:
            results[name] = {"pass": False, "error_type": type(exc).__name__}
    sentinel = runtime_probe(args.sentinel)
    passed = all(result["pass"] for result in results.values()) and sentinel["read_access"] == "denied"
    print(json.dumps({"account_sid": identity(), "access_checks": results, "reference_probe": sentinel,
                      "pass": passed}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
