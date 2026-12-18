"""Small shared helpers for bounded, explicitly selected accelerator work."""

import sys

GPU_WORKER_MIN_AVAILABLE_RAM = 3072 * 1024**2
TORCH_GPU_MIN_HOST_BYTES = 4 * 1024**3
TORCH_GPU_MIN_FREE_BYTES = 2800 * 1024**2
TORCH_CPU_RELAUNCH_REASONS = (
    "worker_host_ram_below_floor", "worker_system_commit_below_floor", "cuda_unavailable",
    "free_vram_below_floor", "cuda_probe_failed",
)
TORCH_CPU_RELAUNCH_FIRST_STATUS = 40


def windows_commit_bytes():
    """Return Windows system commit charge and limit, in bytes."""
    if sys.platform != "win32":
        return None, None
    import ctypes
    from ctypes import wintypes

    class PerformanceInformation(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), *[(field, ctypes.c_size_t) for field in (
            "commit", "limit", "peak", "physical_total", "physical_available", "system_cache",
            "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size",
        )], ("handles", wintypes.DWORD), ("processes", wintypes.DWORD), ("threads", wintypes.DWORD)]

    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.K32GetPerformanceInfo(ctypes.byref(info), info.cb):
        return None, None
    return info.commit * info.page_size, info.limit * info.page_size


def torch_host_pressure(available):
    if available < TORCH_GPU_MIN_HOST_BYTES:
        return "worker_host_ram_below_floor"
    commit, limit = windows_commit_bytes()
    if commit is not None and limit - commit < TORCH_GPU_MIN_HOST_BYTES:
        return "worker_system_commit_below_floor"
    return None


def torch_model_device(torch, available, requested, memory_fraction):
    if requested == "cpu":
        return "cpu", None, None
    pressure = torch_host_pressure(available)
    if pressure is not None:
        return "cpu", pressure, None
    if not torch.cuda.is_available():
        return "cpu", "cuda_unavailable", None
    try:
        free, _ = torch.cuda.mem_get_info(0)
        if free < TORCH_GPU_MIN_FREE_BYTES:
            return "cpu", "free_vram_below_floor", free
        torch.cuda.memory.set_per_process_memory_fraction(memory_fraction, 0)
    except RuntimeError:
        return "cpu", "cuda_probe_failed", None
    return "cuda", None, free


def torch_model_resources(torch, psutil, requested, actual, fallback, free_vram):
    memory = psutil.Process().memory_info()
    commit, limit = windows_commit_bytes()
    return {
        "requested_device": requested, "compute_device": actual, "fallback_reason": fallback,
        "launch_free_vram_bytes": free_vram,
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(0) if torch.cuda.is_initialized() else None,
        "peak_working_set_bytes": getattr(memory, "peak_wset", memory.rss),
        "peak_process_commit_bytes": getattr(memory, "peak_pagefile", None),
        "available_ram_bytes": psutil.virtual_memory().available,
        "system_commit_bytes": commit, "system_commit_limit_bytes": limit,
    }


def request_native_cpu_worker(request, fallback):
    if request.get("allow_native_cpu_relaunch") and fallback in TORCH_CPU_RELAUNCH_REASONS:
        sys.exit(TORCH_CPU_RELAUNCH_FIRST_STATUS + TORCH_CPU_RELAUNCH_REASONS.index(fallback))


def torch_batch_headroom(torch, available, device):
    if device != "cuda":
        return available
    try:
        free, _ = torch.cuda.mem_get_info(0)
        reusable = torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
    except RuntimeError:
        return 0  # Use the smallest padded-token budget if the device cannot be sampled.
    return min(available, free + max(0, reusable))


def effective_compute_device(settings, *, available_bytes=None) -> str:
    """Return the configured device only when extraction can actually select it."""
    if getattr(settings, "compute_device", "cpu") != "cuda":
        return "cpu"
    if available_bytes is None:
        try:
            import psutil
            available_bytes = psutil.virtual_memory().available
        except (ImportError, OSError, AttributeError):
            return "cpu"
    if available_bytes < GPU_WORKER_MIN_AVAILABLE_RAM:
        return "cpu"
    candidates = (getattr(settings, "paddle_gpu_python", None), getattr(settings, "torch_gpu_python", None))
    return "cuda" if any(path is not None and path.is_file() for path in candidates) else "cpu"


def is_cuda_runtime_error(exc: BaseException) -> bool:
    """Return true only for errors that can be retried on CPU without hiding data errors."""
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    if "outofmemory" in name or isinstance(exc, (MemoryError, NotImplementedError)):
        return True
    return any(marker in message for marker in (
        "out of memory", "resource exhausted", "cudnn_status_alloc_failed",
        "cublas_status_alloc_failed", "no kernel image is available", "not compiled with cuda",
        "cuda is not available", "gpu is not available", "unsupported cuda operation",
        "unsupported gpu", "not supported for cuda", "not implemented for gpu",
        "kernel is not registered", "no kernel registered", "not supported for gpu",
    ))
