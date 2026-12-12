"""Compare offline reranking on exactly the same authored synthetic pairs."""

import json
from math import log2
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.core.config import PROJECT_ROOT
from app.core.performance import TreeMemory
from app.retrieval.service import apply_reranking
from scripts.fetch_bge_reranker import REVISION


def quality(rankings, truth, k=3):
    recall = reciprocal = ndcg = 0
    for ranking, relevant in zip(rankings, truth, strict=True):
        recall += sum(key in relevant for key in ranking[:k]) / len(relevant)
        reciprocal += next((1/i for i, key in enumerate(ranking, 1) if key in relevant), 0)
        dcg = sum(relevant.get(key, 0) / log2(i+2) for i, key in enumerate(ranking[:k]))
        ideal = sum(grade / log2(i+2) for i, grade in enumerate(sorted(relevant.values(), reverse=True)[:k]))
        ndcg += dcg / ideal
    return {"recall@3": recall/len(truth), "mrr": reciprocal/len(truth), "ndcg@3": ndcg/len(truth)}


def run():
    texts = [
        "The warehouse stores 48 pencils in aisle seven.",
        "Colored pencils are stocked in the warehouse stationery section.",
        "A garden shed contains shovels and watering cans.",
        "The observatory tracks Jupiter with an optical telescope.",
        "A radio telescope monitors signals from deep space.",
        "Mechanics inspect brakes and replace worn tires.",
        "A mechanic checks tire tread with a gauge before replacing worn tires.",
        "A city bus travels along the river every morning.",
        "A librarian checks returned books for damage.",
        "A bakery sells fresh rye bread and pastries.",
        "The swimming pool closes when thunderstorms approach.",
        "The exhibit displays painted ceramic bowls.",
    ]
    queries = ["How many pencils are stored in the warehouse?", "What instruments track planets in space?",
               "How do mechanics check and replace worn tires?"]
    truth = [{"d0": 2, "d1": 1}, {"d3": 2, "d4": 1}, {"d6": 2, "d5": 1}]
    candidates = [dict(id=f"d{i}", body=body) for i, body in enumerate(texts)]
    batches = [dict(query=query, chunks=candidates) for query in [*queries, queries[0]]]
    truth.append(truth[0])
    payload = json.dumps(dict(model=str(PROJECT_ROOT / ".cache/bge-reranker" / REVISION), batches=batches)).encode()
    worker = PROJECT_ROOT / "app/indexing/reranker_worker.py"
    baseline = subprocess.check_output(["git", "show", "bce415f:app/indexing/reranker_worker.py"])
    executable = PROJECT_ROOT / ".venv-docling/Scripts/python.exe"
    outputs = []
    for mode in ("baseline", "optimized"):
        with TemporaryDirectory() as name:
            env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}
            env.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", USERPROFILE=name)
            command = [str(executable), "-I", str(worker)]
            if mode == "baseline":
                source = Path(name) / "baseline.py"
                source.write_bytes(baseline)
                command = [str(executable), "-I", "-c",
                           "import sys; __file__=sys.argv[1]; exec(compile(open(sys.argv[2],'rb').read(),__file__,'exec'))",
                           str(worker), str(source)]
            memory = TreeMemory()
            started = perf_counter()
            memory.thread.start()
            try:
                subprocess.run(command, input=payload, cwd=name, env=env, stderr=subprocess.DEVNULL, check=True, timeout=900)
            finally:
                memory.stop.set()
                memory.thread.join()
            wall = perf_counter() - started
            result = json.loads((Path(name) / "reranking.json").read_bytes())
            results = [{"rrf": [row["id"] for row in batch["chunks"]]} for batch in batches]
            apply_reranking(results, batches, result)
            assert all(not item["reranker_unscored"] for item in results)
            rankings = [item["reranked"] for item in results]
            result["performance"].setdefault("model_initializations", 1)
            print(json.dumps(dict(mode=mode, wall_s=wall, worker_s=result["duration_ms"]/1000,
                                  peak_tree_mib=memory.peak/2**20,
                                  worker_peak_mib=result["peak_working_set_bytes"]/2**20,
                                  **quality(rankings, truth), **result["performance"])), flush=True)
            outputs.append((rankings, result["batches"]))
    (original, left), (optimized, right) = outputs
    delta = max(abs(score-right[i]["scores"][key]) for i, row in enumerate(left) for key, score in row["scores"].items())
    print(f"Maximum absolute score difference: {delta:.9g}; identical rankings: {original == optimized}", flush=True)
    assert delta <= 1e-4 and original == optimized


if __name__ == "__main__":
    run()
