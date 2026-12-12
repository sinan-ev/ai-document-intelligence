"""Offline comparison using authored synthetic text and the pinned local BGE-M3."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.core.config import PROJECT_ROOT
from app.core.performance import TreeMemory
from app.indexing.vector_index import validate_vectors
from scripts.fetch_bge_m3_tokenizer import REVISION


def run():
    documents = ["Warehouse aisles store pencils and notebooks.",
                 "The observatory tracks planets and distant stars.",
                 "Gardeners grow lettuce, spinach and kale.",
                 "Mechanics inspect brakes and replace worn tires."]
    queries = ["Where are pencils stocked?", "Which equipment tracks stars?",
               "What leafy vegetables grow in the garden?", "Who repairs worn tires?"]
    bodies = documents * 6 + queries
    rows = [dict(id=str(i), body=body) for i, body in enumerate(bodies)]
    payload = json.dumps(dict(model=str(PROJECT_ROOT / ".cache/bge-m3-model" / REVISION), chunks=rows)).encode()
    worker = PROJECT_ROOT / "app/indexing/embedding_worker.py"
    baseline = subprocess.check_output(["git", "show", "cb88663:app/indexing/embedding_worker.py"])
    executable = PROJECT_ROOT / ".venv-docling/Scripts/python.exe"
    outputs = []
    for label in ("baseline", "optimized"):
        with TemporaryDirectory() as name:
            env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
            env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", USERPROFILE=name)
            command = [str(executable), "-I", str(worker)]
            if label == "baseline":
                source = Path(name) / "baseline.py"
                source.write_bytes(baseline)
                command = [str(executable), "-I", "-c",
                           "import sys; __file__=sys.argv[1]; exec(compile(open(sys.argv[2],'rb').read(),__file__,'exec'))",
                           str(worker), str(source)]
            memory = TreeMemory()
            start = perf_counter()
            memory.thread.start()
            try:
                subprocess.run(command, input=payload, cwd=name, env=env, stderr=subprocess.DEVNULL, check=True, timeout=900)
            finally:
                memory.stop.set()
                memory.thread.join()
            result = json.loads((Path(name) / "embeddings.json").read_bytes())
            vectors = validate_vectors(result, {r["id"]: "" for r in rows}, "synthetic")
            by_id = {int(r["chunk_id"]): r["value"] for r in vectors}
            rankings = [sorted(range(4), key=lambda i: -sum(a*b for a, b in zip(by_id[i], by_id[q], strict=True)))
                        for q in range(24, 28)]
            result["performance"].setdefault("model_initializations", 1)
            print(json.dumps(dict(mode=label, wall_s=perf_counter()-start, peak_tree_mib=memory.peak/2**20,
                                  worker_peak_mib=result["peak_working_set_bytes"]/2**20,
                                  rankings=rankings, **result["performance"])), flush=True)
            assert [rank[0] for rank in rankings] == list(range(4))
            outputs.append((by_id, rankings))
    (original, ranks), (optimized, new_ranks) = outputs
    maximum = max(abs(a-b) for i in original for a, b in zip(original[i], optimized[i], strict=True))
    print(f"Maximum absolute coordinate difference: {maximum:.9g}", flush=True)
    assert maximum <= 1e-5 and ranks == new_ranks


if __name__ == "__main__":
    run()
