import pytest

from app.indexing.embedding_worker import batch_count, encode_batches


def test_memory_aware_batches_preserve_ordered_mapping_and_retry_allocation():
    calls = []

    class Model:
        def encode(self, texts):
            calls.append(tuple(texts))
            if len(texts) > 2:
                raise RuntimeError("CPU allocator out of memory")
            return [f"vector {text}" for text in texts]

    lengths = {"short": 4, "longest": 90, "middle": 25, "two": 2}
    vectors, batches, retries = encode_batches(Model().encode, lengths, lambda: 3 * 1024**3, 4)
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
        encode_batches(Model().encode, {"text": 2}, lambda: 3 * 1024**3, 4)
