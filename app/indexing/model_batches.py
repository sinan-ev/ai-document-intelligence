"""Bound padded model batches and retry CPU allocation failures in place."""

import gc


def batch_count(lengths, available, cap):
    # Keep longer inputs single and bound padded tokens as host headroom falls.
    token_budget = 2048 if available < 1536 * 1024**2 else 4096 if available < 2560 * 1024**2 else 8192
    return max(1, min(cap, len(lengths), token_budget // lengths[0]))


def infer_batches(infer, lengths, available, cap):
    pending = sorted(lengths, key=lengths.get, reverse=True)
    outputs = {}
    offset = batches = retries = 0
    while offset < len(pending):
        size = batch_count([lengths[text] for text in pending[offset:offset+cap]], available(), cap)
        items = pending[offset:offset+size]
        try:
            values = infer(items)
        except (MemoryError, RuntimeError) as exc:
            allocation_failure = isinstance(exc, MemoryError) or any(
                marker in str(exc).lower() for marker in ("out of memory", "can't allocate memory")
            )
            if not allocation_failure or size == 1:
                raise
        else:
            outputs.update(zip(items, values, strict=True))
            offset += size
            batches += 1
            continue
        cap = max(1, size // 2)
        retries += 1
        gc.collect()
    return outputs, batches, retries
