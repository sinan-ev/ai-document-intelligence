import json
import subprocess
from types import SimpleNamespace

import pytest

from app.core.exceptions import IndexingError
from app.indexing.reranker_worker import score_pairs
from app.indexing.vector_index import run_model
from app.retrieval.service import RERANKER_REVISION, apply_reranking


def test_reranker_reuses_pairs_and_preserves_candidates_after_allocation_failure():
    first = {"query": "pencils", "chunks": [{"id": "a", "body": "4"}, {"id": "b", "body": "2"},
                                         {"id": "long", "body": "101"}]}
    second = {"query": "pencils", "chunks": [{"id": "copied", "body": "4"}, {"id": "different", "body": "3"}]}
    calls = []

    def tokenize(_, body):
        return {"input_ids": [int(body)] * int(body)}

    def infer(features):
        calls.append([len(feature["input_ids"]) for feature in features])
        if len(features) > 1:
            raise RuntimeError("CPU allocator out of memory")
        return [float(length) for length in calls[-1]]

    batches, forwards, retries, count = score_pairs([first, second], tokenize, infer, 100, lambda: 2**32, 4)
    assert (forwards, retries, count) == (3, 1, 4)
    assert calls == [[4, 3, 2], [4], [3], [2]]
    assert batches == [{"scores": {"a": 4., "b": 2.}, "unscored": ["long"]},
                       {"scores": {"copied": 4., "different": 3.}, "unscored": []}]


def test_close_pairs_use_singleton_scores_and_ties_keep_candidate_order():
    batch = {"query": "units", "chunks": [{"id": "b", "body": "b"}, {"id": "a", "body": "a"}]}
    calls = []

    def tokenize(_, body):
        return {"input_ids": [body]}

    def infer(features):
        calls.append(len(features))
        return [1.0, 1.000001] if len(features) > 1 else [1.0]

    scores, _, _, _ = score_pairs([batch], tokenize, infer, 8, lambda: 2**32, 4)
    result = {"rrf": ["b", "a", "tail"], "protected_ids": ["tail"]}
    scores[0]["scores"] = {"a": 1.0, "b": 1.0}
    apply_reranking([result], [batch], {"revision": RERANKER_REVISION, "batches": scores})
    assert calls == [2, 1, 1]
    assert result["reranked"] == ["b", "a", "tail"]
    assert result["protected_ids"] == ["tail"]


def test_ties_already_scored_as_singletons_need_no_extra_forward():
    calls = []
    batch = {"query": "units", "chunks": [{"id": "a", "body": "a"}, {"id": "b", "body": "b"}]}

    def infer(features):
        calls.append(len(features))
        return [1.0] * len(features)

    result, forwards, retries, _ = score_pairs(
        [batch], lambda _, body: {"input_ids": [body]}, infer, 8, lambda: 2**32, 1,
    )
    assert result == [{"scores": {"a": 1.0, "b": 1.0}, "unscored": []}]
    assert (calls, forwards, retries) == ([1, 1], 2, 0)


def test_incomplete_reranking_keeps_entire_original_result():
    results = [{"rrf": ["a"]}, {"rrf": ["b"]}]
    batches = [{"chunks": [{"id": "a"}]}, {"chunks": [{"id": "b"}]}]
    with pytest.raises(IndexingError, match="invalid_reranker_scores"):
        apply_reranking(results, batches, {
            "revision": RERANKER_REVISION,
            "batches": [{"scores": {"a": 1.0}, "unscored": []}, {"scores": {}, "unscored": []}],
        })
    assert results == [{"rrf": ["a"]}, {"rrf": ["b"]}]


def test_timed_out_worker_discards_partial_output_and_can_restart(tmp_path, monkeypatch):
    stages = []

    def worker(command, env, stage, request, timeout):
        stages.append(stage)
        output = stage / "reranking.json"
        if len(stages) == 1:
            output.write_text('{"stale": true}')
            raise subprocess.TimeoutExpired(command, timeout)
        output.write_text(json.dumps({"revision": RERANKER_REVISION, "batches": []}))
        return 0

    monkeypatch.setattr("app.indexing.vector_index.run_worker_process", worker)
    settings = SimpleNamespace(processed_dir=tmp_path)
    with pytest.raises(IndexingError, match="bge_m3_worker_timeout"):
        run_model(settings, "reranker_worker.py", {}, "reranking.json")
    assert not stages[0].exists()
    assert run_model(settings, "reranker_worker.py", {}, "reranking.json")["batches"] == []
    assert stages[0] != stages[1] and not stages[1].exists()


@pytest.mark.parametrize("published", [False, True])
def test_cuda_startup_refusal_relaunches_cpu_only_before_output(tmp_path, monkeypatch, published):
    from app.core.compute import TORCH_CPU_RELAUNCH_FIRST_STATUS

    device_requests = []

    def worker(command, env, stage, request, timeout):
        device = json.loads(request)["compute_device"]
        device_requests.append(device)
        if device == "cuda":
            assert command[0] == str(gpu_python)
            if published:
                (stage / "reranking.json").write_text("{}", encoding="utf-8")
            return TORCH_CPU_RELAUNCH_FIRST_STATUS
        assert command[0] != str(gpu_python)
        (stage / "reranking.json").write_text('{"compute_device":"cpu"}', encoding="utf-8")
        return 0

    gpu_python = tmp_path / "gpu-python"
    settings = SimpleNamespace(processed_dir=tmp_path, compute_device="cuda", torch_gpu_python=gpu_python)
    monkeypatch.setattr("app.indexing.vector_index.model_route", lambda _: ("cuda", None, 4 * 1024**3))
    monkeypatch.setattr("app.indexing.vector_index.run_worker_process", worker)
    if published:
        with pytest.raises(IndexingError, match="model_cpu_relaunch_after_worker_output"):
            run_model(settings, "reranker_worker.py", {}, "reranking.json")
        assert device_requests == ["cuda"]
    else:
        result = run_model(settings, "reranker_worker.py", {}, "reranking.json")
        assert device_requests == ["cuda", "cpu"]
        assert result["compute_device"] == "cpu"
        assert result["fallback_reason"] == "worker_host_ram_below_floor"

def test_retrieval_timeout_keeps_exact_evidence_and_fusion_order(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from app.retrieval import service

    model = tmp_path / ".cache/bge-reranker" / RERANKER_REVISION / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.touch()
    monkeypatch.setattr(service, "PROJECT_ROOT", tmp_path)
    db = SimpleNamespace(execute=lambda *_: SimpleNamespace(scalar_one_or_none=lambda: "complete"))
    engine = SimpleNamespace(connect=lambda: nullcontext(db))
    monkeypatch.setattr(service, "embed_local", lambda *_: {"duration_ms": 1, "peak_working_set_bytes": 0})
    monkeypatch.setattr(service, "validate_vectors", lambda *_: [{"chunk_id": "0", "value": [1]}])
    monkeypatch.setattr(service, "read_evidence", lambda *_: ({}, []))
    monkeypatch.setattr(service, "request_candidates", lambda *_: [None])
    evidence = [{"id": "a", "kind": "chunk", "payload": {"text": "Count: 48 pencils", "page": 1}}]
    monkeypatch.setattr(service, "retrieve_task", lambda *args, **kw: {
        "rrf": ["a"], "evidence": evidence, "protected_ids": ["a"],
    })

    def timeout(*_):
        raise IndexingError("bge_m3_worker_timeout")

    monkeypatch.setattr(service, "run_model", timeout)
    result = service.retrieve_tasks(engine, SimpleNamespace(reranking_batch_size=4), "revision",
                                    [SimpleNamespace(objective="Count pencils", search_terms=[])],
                                    {"chunking": {"source_exceptions": [], "failures": []},
                                     "reconstruction": {"unresolved": []}})
    assert result["reranker_status"] == "failed"
    assert result["results"] == [{"rrf": ["a"], "evidence": evidence, "protected_ids": ["a"]}]

def test_worker_tree_timeout_releases_child_and_work_dir(tmp_path):
    import os
    import sys
    import psutil
    from app.core.worker_process import run_worker_process

    stage = tmp_path / "worker"
    stage.mkdir()
    program = (
        "import subprocess,sys,time,pathlib;"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(90)']);"
        "pathlib.Path('child.pid').write_text(str(child.pid));"
        "time.sleep(90)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        run_worker_process([sys.executable, "-c", program], dict(os.environ), stage, b"", 4)
    marker = stage / "child.pid"
    assert marker.is_file()
    assert not psutil.pid_exists(int(marker.read_text()))
    marker.unlink()
    stage.rmdir()
