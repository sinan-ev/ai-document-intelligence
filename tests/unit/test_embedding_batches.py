import pytest

from app.indexing.model_batches import batch_count, infer_batches


def test_memory_aware_batches_preserve_ordered_mapping_and_retry_allocation():
    calls = []

    class Model:
        def encode(self, texts):
            calls.append(tuple(texts))
            if len(texts) > 2:
                raise RuntimeError("CPU allocator out of memory")
            return [f"vector {text}" for text in texts]

    lengths = {"short": 4, "longest": 90, "middle": 25, "two": 2}
    vectors, batches, retries = infer_batches(Model().encode, lengths, lambda: 3 * 1024**3, 4)
    assert vectors == {text: f"vector {text}" for text in lengths}
    assert calls == [("longest", "middle", "short", "two"),
                     ("longest", "middle"), ("short", "two")]
    assert (batches, retries) == (2, 1)
    assert batch_count([8192, 4096], 3 * 1024**3, 8) == 1
    assert batch_count([1024] * 8, 1024**3, 8) == 2


def test_unrecoverable_failure_is_propagated():
    class Model:
        def encode(self, *_args, **_options):
            raise RuntimeError("invalid input")

    with pytest.raises(RuntimeError, match="invalid input"):
        infer_batches(Model().encode, {"text": 2}, lambda: 3 * 1024**3, 4)

def test_bulk_threads_require_explicit_batch_opt_in_and_resource_headroom():
    from types import SimpleNamespace
    from app.indexing.embedding_worker import bulk_cpu_threads
    from app.core.config import Settings

    resource = SimpleNamespace(cpu_count=lambda logical: 8,
                               Process=lambda: SimpleNamespace(cpu_affinity=lambda: [0, 1, 2, 3]),
                               virtual_memory=lambda: SimpleNamespace(available=4 * 1024**3),
                               Error=RuntimeError)
    payload = {"chunks": [{}] * 32, "batch_size": Settings(_env_file=None).embedding_batch_size}
    assert bulk_cpu_threads(payload, resource) == 2
    assert bulk_cpu_threads({**payload, "batch_size": 8}, resource) == 4
    resource.virtual_memory = lambda: SimpleNamespace(available=3 * 1024**3 - 1)
    assert bulk_cpu_threads({**payload, "batch_size": 8}, resource) == 2
