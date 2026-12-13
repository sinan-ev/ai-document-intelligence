"""Local PaddleOCR-VL crop inference with pinned CPU assets and bounded I/O."""

import base64
import json
import os
import re
import secrets
import socket
import subprocess
from hashlib import file_digest
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import cv2
import psutil

SERVER = "bin/llama-server.exe"
MODEL = "PaddleOCR-VL-1.5/PaddleOCR-VL-1.5.gguf"
PROJECTOR = "PaddleOCR-VL-1.5-mmproj/PaddleOCR-VL-1.5-mmproj.gguf"
ASSETS = {
    SERVER: "8f3d4c007ce18d85ceb1258030510c4270a4a6d4cc6273a29ac348d4a580f9a9",
    MODEL: "299051d54faa065abc505cc39b8383ea338fd3020c775ea3e0ba514a7022328c",
    PROJECTOR: "e7f1a72400fba517046f90d964e2fa0f4dac7781ee3b1bc5d2022f5f8cecbd87",
}
VERSION = "PaddleOCR-VL-1.5 GGUF cc977c1 / llama.cpp b13171"
MIN_AVAILABLE_BYTES = 3 * 1024**3


class VisualInitializationError(RuntimeError):
    """Safe reason code for a failed local visual preflight."""


class NoVisualRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def close_server(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def require_startup_memory():
    deadline = monotonic() + 3
    while psutil.virtual_memory().available < MIN_AVAILABLE_BYTES:
        if monotonic() >= deadline:
            raise VisualInitializationError("visual_insufficient_available_ram")
        sleep(.25)


def parse_chart(text):
    lines = [[cell.strip() for cell in line.strip().strip("|").split("|")]
             for line in text.splitlines() if "|" in line and not re.fullmatch(r"[\s|:-]+", line)]
    if (len(lines) < 3 or len(lines[0]) < 2 or any(len(row) != len(lines[0]) for row in lines)
            or any(not cell for row in lines for cell in row) or len({row[0] for row in lines[1:]}) != len(lines)-1
            or not all(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?%?", value)
                       for row in lines[1:] for value in row[1:])):
        return None
    return {"columns": lines[0], "rows": lines[1:]}


def parse_diagram(text):
    edges = []
    for line in text.splitlines():
        labels = [label.strip() for label in re.split(r"→|->", line)]
        if 1 < len(labels) <= 16 and all(labels):
            edges.extend([[left, right] for left, right in zip(labels, labels[1:]) if left != right])
    return edges


def open_reader(root, stack):
    if os.name != "nt":
        raise VisualInitializationError("visual_platform_unsupported")
    for name, checksum in ASSETS.items():
        try:
            with (root / name).open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != checksum:
                    raise VisualInitializationError("visual_asset_integrity_mismatch")
        except FileNotFoundError:
            raise VisualInitializationError("visual_asset_missing") from None
        except PermissionError:
            raise VisualInitializationError("visual_asset_access_denied") from None
    require_startup_memory()
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    token = secrets.token_hex(24)
    try:
        proc = subprocess.Popen(
            [str(root / SERVER), "-m", str(root / MODEL), "--mmproj", str(root / PROJECTOR),
             "-ngl", "0", "--no-mmproj-offload", "--no-warmup", "-c", "4096", "-t", "4",
             "--parallel", "1", "--host", "127.0.0.1", "--port", str(port), "--api-key", token],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except PermissionError:
        raise VisualInitializationError("visual_executable_access_denied") from None
    except OSError:
        raise VisualInitializationError("visual_executable_launch_failed") from None
    stack.callback(close_server, proc)
    local = build_opener(ProxyHandler({}), NoVisualRedirect())
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    deadline = monotonic() + 25
    while monotonic() < deadline and proc.poll() is None:
        try:
            with local.open(Request(origin + "/health", headers=headers), timeout=2) as response:
                if response.status == 200:
                    break
        except URLError:
            sleep(.3)
    else:
        raise VisualInitializationError(
            "visual_engine_exited" if proc.poll() is not None else "visual_engine_not_ready"
        )

    def read(image, job, metrics=None):
        h, w = image.shape[:2]
        if max(h, w) > 960:
            factor = 960/max(h, w)
            image = cv2.resize(image, (round(w*factor), round(h*factor)), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", image)
        if not ok or len(encoded) > 4 * 1024**2:
            raise ValueError("Visual image encoding failed")
        data_url = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")

        def infer(prompt):
            if metrics is not None:
                metrics["vision_calls"] += 1
            content = [{"type": "image_url", "image_url": {"url": data_url}}, {"type": "text", "text": prompt}]
            query = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 384}
            with local.open(Request(origin + "/v1/chat/completions", headers=headers,
                                    data=json.dumps(query).encode()), timeout=65) as response:
                result = json.loads(response.read(128 * 1024))
            choice = result["choices"][0]
            return choice["message"]["content"], choice["finish_reason"], result.get("usage", {})

        diagram = job.get("visual_classification") == "diagram"
        text, finish, usage = infer("OCR:" if diagram else "Chart Recognition:")
        chart = parse_chart(text) if not diagram and finish == "stop" else None
        alternate, edges = None, []
        if diagram:
            edges = parse_diagram(text) if finish == "stop" else []
        elif chart is None:
            alternate = {"text": text, "finish_reason": finish, "usage": usage}
            text, finish, usage = infer("OCR:")
            edges = parse_diagram(text) if finish == "stop" else []
        return [{"kind": "chart_or_figure", "bbox": job["figure_bbox"], "raw_text": text,
                 "label": "visual_candidate", "supporting": True,
                 "attributes": {"chart": chart, "directed_edges": edges, "alternate": alternate,
                                "input_scope_bbox": job["bbox"],
                                "input_artifact_sha256": job["artifact"]["sha256"],
                                "coordinate_precision": "figure_scope_only",
                                "model_version": VERSION,
                                "prompt_tokens": usage.get("prompt_tokens"),
                                "completion_tokens": usage.get("completion_tokens"),
                                "worker_peak_bytes": getattr(psutil.Process(proc.pid).memory_info(), "peak_wset", None),
                                "finish_reason": finish}}] if text.strip() else []

    return read
