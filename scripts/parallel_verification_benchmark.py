"""Benchmark scan-artifact verification on identical authored PNGs."""

import json
import random
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, process_time
from types import SimpleNamespace
from unittest.mock import patch

import psutil
from PIL import Image

from app.preprocessing import service
from app.schemas.pdf_analysis import AnalysisOptions, Artifact


def profile(check):
    stop = Event()
    used, cpu = [], []

    def sample():
        psutil.cpu_percent()
        while not stop.wait(.01):
            memory = psutil.virtual_memory()
            used.append((memory.total - memory.available) / 2**20)
            cpu.append(psutil.cpu_percent())

    thread = Thread(target=sample)
    thread.start()
    start, processor = perf_counter(), process_time()
    try:
        check()
    finally:
        wall = perf_counter() - start
        core_percent = (process_time() - processor) / wall * 100
        stop.set()
        thread.join()
    return dict(wall_s=wall, cpu_core_pct=core_percent, system_cpu_pct=mean(cpu),
                peak_system_used_mib=max(used))


def run():
    with TemporaryDirectory() as name:
        root = Path(name).resolve()
        random_source = random.Random(7)
        pages = []
        for index in range(1, 57):
            path = root / f"p{index}-raw.png"
            image = Image.frombytes("RGB", (1024, 1024), random_source.randbytes(3*1024**2))
            image.save(path)
            data = path.read_bytes()
            transform = (1, 0, 0, 1, 0, 0)
            pages.append(SimpleNamespace(artifacts=[Artifact(
                name=path.name, size_bytes=len(data), sha256=sha256(data).hexdigest(), width=1024, height=1024,
                source_to_image=transform, image_to_source=transform, operations=["synthetic PNG"],
            )]))
        result = SimpleNamespace(pages=pages, options=AnalysisOptions())
        service.verify_images(root, result)
        modes = {"sequential": [], "controlled": []}
        waves = 0
        original_record = service.record
        original_verify = service.verify_image
        names = []

        def verify(root, image):
            original_verify(root, image)
            names.append(image.name)

        def exercise(parallel):
            names.clear()
            measured = profile(lambda: service.verify_images(root, result, parallel=parallel))
            assert sorted(names) == sorted(page.artifacts[0].name for page in pages)
            return measured

        def record(name, *args):
            nonlocal waves
            if name == "artifact_verify_parallel_batches":
                waves += 1
            return original_record(name, *args)

        with patch.object(service, "record", record), patch.object(service, "verify_image", verify):
            for mode in ("sequential", "controlled", "controlled", "sequential", "sequential", "controlled"):
                modes[mode].append(exercise(mode == "controlled"))
            print(json.dumps(dict(trials=modes, admitted_waves=waves, artifacts=len(pages),
                                  bytes_verified_per_run=sum(p.artifacts[0].size_bytes for p in pages),
                                  medians={mode: {key: median(r[key] for r in rows) for key in rows[0]}
                                           for mode, rows in modes.items()})), flush=True)
            before = waves
            low = SimpleNamespace(cpu_count=psutil.cpu_count, Process=psutil.Process, Error=psutil.Error,
                                  virtual_memory=lambda: SimpleNamespace(available=service.MIN_PARALLEL_VERIFY_BYTES-1))
            with patch.object(service, "psutil", low):
                measurements = exercise(True)
            assert waves == before
            print(json.dumps(dict(low_ram=measurements, admitted_waves=0, artifacts=len(pages))), flush=True)


if __name__ == "__main__":
    run()
