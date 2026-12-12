"""Run exactly one selected extraction engine in its approved environment."""

import json
import sys
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import psutil

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.extraction import pdf_adapters as adapters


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


def main():
    cv2.setNumThreads(1)
    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    if request["version"] != 1:
        return 2
    outputs = {}
    verified = set()
    metrics = dict(inference_ms=0, image_decode_ms=0, image_verify_ms=0, ocr_calls=0, vision_calls=0)
    with ExitStack() as stack:
        from app.extraction.visual_vl import VisualInitializationError

        init = perf_counter()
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
        init_ms = (perf_counter()-init)*1000
        for job in request["jobs"]:
            started = perf_counter()
            result = dict(status="failed", elements=[], error=None)
            try:
                if reader is None:
                    result["error"] = init_error
                elif request["tool"] == "PyMuPDF":
                    then = perf_counter()
                    result["elements"] = reader(job)
                    metrics["inference_ms"] += (perf_counter()-then)*1000
                else:
                    artifact = job["artifact"]
                    if artifact["name"] not in verified:
                        then = perf_counter()
                        if sha256(Path(artifact["name"]).read_bytes()).hexdigest() != artifact["sha256"]:
                            raise ValueError("Image integrity failed")
                        verified.add(artifact["name"])
                        metrics["image_verify_ms"] += (perf_counter()-then)*1000
                    then = perf_counter()
                    image, mapping = adapters.image_scope(job)
                    metrics["image_decode_ms"] += (perf_counter()-then)*1000
                    if request["tool"] in {"PaddleOCR", "Tesseract"}:
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        if int(gray.max()) - int(gray.min()) <= 5:
                            result["status"] = "blank"
                    if result["status"] != "blank":
                        then = perf_counter()
                        try:
                            if request["tool"] == "PaddleOCR-VL":
                                result["elements"] = reader(image, job, metrics)
                            else:
                                metrics["ocr_calls"] += 1
                                result["elements"] = reader(image, mapping)
                        finally:
                            metrics["inference_ms"] += (perf_counter()-then)*1000
                if reader is not None and result["status"] != "blank":
                    result["status"] = "extracted" if result["elements"] else "empty"
            except Exception:
                result.update(status="failed", elements=[], error="region_inference_failed")
            result["duration_ms"] = (perf_counter()-started)*1000
            outputs[job["key"]] = result
    own_peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    peaks = [source.get("attributes", {}).get("worker_peak_bytes") for result in outputs.values()
             for source in result["elements"]]
    summary = dict(results=outputs, initialization_ms=init_ms, version=build, performance=metrics,
                   peak_working_set_bytes=max((v for v in [own_peak, *peaks] if v is not None), default=None))
    with Path("worker-result.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
