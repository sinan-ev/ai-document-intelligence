"""Run a selected extraction engine in its approved environment (one-shot or persistent)."""

import gc
import json
import os
import re
import sys
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import cv2
import psutil

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.extraction import pdf_adapters as adapters

MAX_REQUEST_BYTES = 32 * 1024**2
DEFAULT_MIN_AVAILABLE_RAM_BYTES = 768 * 1024**2
DEFAULT_MAX_WORKER_RSS_BYTES = 2800 * 1024**2
OUTPUT_PATTERN = re.compile(r"^worker-result(?:-\d+)?\.json$")


def run(request, stack):
    tool = request["tool"]
    cache = Path(request["cache"])
    source = None
    if tool == "PyMuPDF":
        import pymupdf as fitz

        data = Path("source.pdf").read_bytes()
        if sha256(data).hexdigest() != request["sha256"]:
            raise ValueError("Source integrity failed")
        source = stack.enter_context(fitz.open(stream=data, filetype="pdf"))
        return adapters.native_reader(source), version("PyMuPDF")
    if tool in {"PaddleOCR", "PP-StructureV3"}:
        return adapters.paddle_reader(cache, tables=tool == "PP-StructureV3"), version("paddleocr")
    if tool == "Docling":
        return adapters.docling_reader(cache), version("docling")
    if tool == "Tesseract":
        return adapters.tesseract_reader(cache), version("pytesseract")
    if tool == "PaddleOCR-VL":
        from app.extraction.visual_vl import VERSION, open_reader

        return open_reader(cache, stack), VERSION
    raise ValueError("Unsupported tool")


def validate_output_name(name: str) -> Path:
    if not isinstance(name, str) or not OUTPUT_PATTERN.fullmatch(name):
        raise ValueError("Invalid worker output filename")
    return Path(name)


def process_memory_bytes() -> tuple[int, int]:
    process = psutil.Process()
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return rss, psutil.virtual_memory().available


def execute_batch(
    request: dict,
    reader,
    build: str | None,
    init_ms: float,
    init_error: str | None,
    *,
    decoded_cache: dict,
    worker_reused: bool,
) -> tuple[dict, int, int, bool]:
    decoded_cache.clear()
    outputs = {}
    metrics = dict(inference_ms=0, inference_cpu_ms=0, image_decode_ms=0, image_verify_ms=0, ocr_calls=0, vision_calls=0)
    min_avail = int(request.get("min_available_bytes", DEFAULT_MIN_AVAILABLE_RAM_BYTES))
    max_rss = int(request.get("max_worker_rss_bytes", DEFAULT_MAX_WORKER_RSS_BYTES))
    if reader is not None and request["tool"] == "PaddleOCR-VL":
        rss, available = process_memory_bytes()
        if available < min_avail or rss > max_rss:
            reader = None
            init_error = "visual_insufficient_available_ram" if available < min_avail else "visual_worker_memory_limit"
    for job in request["jobs"]:
        started = perf_counter()
        result = dict(status="failed", elements=[], error=None)
        try:
            if reader is None:
                result["error"] = init_error
            elif request["tool"] == "PyMuPDF":
                then = perf_counter()
                result["elements"] = reader(job)
                metrics["inference_ms"] += (perf_counter() - then) * 1000
            else:
                artifact = job["artifact"]
                name = artifact["name"]
                if not re.fullmatch(r"[A-Za-z0-9-]+\.png", name) or Path(name).is_symlink():
                    raise ValueError("Invalid image artifact path")
                verified_bytes = None
                cache_hit = (
                    decoded_cache.get("name") == artifact["name"]
                    and decoded_cache.get("sha256") == artifact["sha256"]
                    and decoded_cache.get("image") is not None
                )
                if not cache_hit:
                    then = perf_counter()
                    verified_bytes = Path(artifact["name"]).read_bytes()
                    if sha256(verified_bytes).hexdigest() != artifact["sha256"]:
                        raise ValueError("Image integrity failed")
                    metrics["image_verify_ms"] += (perf_counter() - then) * 1000
                then = perf_counter()
                image, mapping = adapters.image_scope(job, decoded_cache=decoded_cache, verified_bytes=verified_bytes)
                metrics["image_decode_ms"] += (perf_counter() - then) * 1000
                if request["tool"] in {"PaddleOCR", "Tesseract"}:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    if int(gray.max()) - int(gray.min()) <= 5:
                        result["status"] = "blank"
                if result["status"] != "blank":
                    then, cpu = perf_counter(), process_time()
                    try:
                        if request["tool"] == "PaddleOCR-VL":
                            result["elements"] = reader(image, job, metrics)
                        else:
                            metrics["ocr_calls"] += 1
                            result["elements"] = reader(image, mapping)
                    finally:
                        metrics["inference_ms"] += (perf_counter() - then) * 1000
                        metrics["inference_cpu_ms"] += (process_time() - cpu) * 1000
            if reader is not None and result["status"] != "blank":
                result["status"] = "extracted" if result["elements"] else "empty"
        except Exception:
            result.update(status="failed", elements=[], error="region_inference_failed")
        result["duration_ms"] = (perf_counter() - started) * 1000
        outputs[job["key"]] = result
    gc.collect()
    own_peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    peaks = [
        source.get("attributes", {}).get("worker_peak_bytes")
        for result in outputs.values()
        for source in result["elements"]
    ]
    rss_bytes, available_bytes = process_memory_bytes()
    recycle = available_bytes < min_avail or rss_bytes > max_rss
    if init_error in {"visual_insufficient_available_ram", "visual_worker_memory_limit"}:
        recycle = True
    summary = dict(
        results=outputs,
        initialization_ms=init_ms,
        worker_reused=worker_reused,
        version=build,
        performance=metrics,
        rss_bytes=rss_bytes,
        available_bytes=available_bytes,
        recycle=recycle,
        peak_working_set_bytes=max((v for v in [own_peak, *peaks] if v is not None), default=None),
    )
    output_path = validate_output_name(request.get("output", "worker-result.json"))
    with output_path.open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, allow_nan=False)
    return summary, rss_bytes, available_bytes, recycle


def init_engine(request: dict, stack: ExitStack):
    from app.extraction.visual_vl import VisualInitializationError

    init = perf_counter()
    init_error = None
    try:
        reader, build = run(request, stack)
    except VisualInitializationError as exc:
        reader, build = None, None
        init_error = str(exc)
    except (FileNotFoundError, ImportError):
        reader, build = None, None
        init_error = "local_engine_or_model_unavailable"
    except Exception:
        reader, build = None, None
        init_error = "engine_initialization_failed"
    return reader, build, (perf_counter() - init) * 1000, init_error


def run_persistent() -> int:
    # Reserve the original stdout pipe for framed worker acknowledgments and silence library stdout noise.
    protocol_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.close(devnull_fd)
    protocol_out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    decoded_cache: dict = {}
    session_identity = None
    reader = build = init_error = None
    with ExitStack() as stack:
        while True:
            raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_REQUEST_BYTES:
                protocol_out.write(json.dumps({"ok": False, "error": "request_too_large"}) + "\n")
                protocol_out.flush()
                return 2
            request = json.loads(raw)
            if request.get("version") != 1:
                protocol_out.write(json.dumps({"ok": False, "error": "unsupported_version"}) + "\n")
                protocol_out.flush()
                return 2
            identity = (request["tool"], request["cache"], request["sha256"])
            if session_identity is None:
                session_identity = identity
                reader, build, init_ms, init_error = init_engine(request, stack)
                worker_reused = False
            elif identity != session_identity:
                protocol_out.write(json.dumps({"ok": False, "error": "worker_identity_mismatch"}) + "\n")
                protocol_out.flush()
                return 2
            else:
                init_ms = 0.0
                worker_reused = True
            summary, rss_bytes, available_bytes, recycle = execute_batch(
                request,
                reader,
                build,
                init_ms,
                init_error,
                decoded_cache=decoded_cache,
                worker_reused=worker_reused,
            )
            ack = {
                "ok": True,
                "output": request.get("output", "worker-result.json"),
                "rss_bytes": rss_bytes,
                "available_bytes": available_bytes,
                "recycle": recycle or reader is None,
            }
            protocol_out.write(json.dumps(ack, allow_nan=False) + "\n")
            protocol_out.flush()
            if recycle or reader is None:
                break
    return 0


def main():
    cv2.setNumThreads(1)
    if "--persistent" in sys.argv[1:]:
        return run_persistent()
    request = json.loads(sys.stdin.buffer.read(MAX_REQUEST_BYTES))
    if request["version"] != 1:
        return 2
    decoded_cache: dict = {}
    with ExitStack() as stack:
        reader, build, init_ms, init_error = init_engine(request, stack)
        execute_batch(
            request,
            reader,
            build,
            init_ms,
            init_error,
            decoded_cache=decoded_cache,
            worker_reused=False,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
