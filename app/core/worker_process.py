"""Bound worker lifetime, including Windows virtual-environment launcher children."""

import subprocess
from time import monotonic

import psutil


def terminate_process_tree(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        process.kill()
    except OSError:
        pass
    if children:
        psutil.wait_procs(children, timeout=5)


def run_worker_process(command, env, stage, request, timeout, *, heartbeat=None,
                       total_timeout=None, clock=monotonic):
    with subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as process:
        try:
            if heartbeat is None:
                process.communicate(request, timeout=timeout)
            else:
                _wait_for_progress(process, command, request, timeout, total_timeout, heartbeat, clock)
        except BaseException:
            terminate_process_tree(process)
            process.communicate(timeout=10)
            raise
        return process.returncode


def _wait_for_progress(process, command, request, timeout, total_timeout, heartbeat, clock):
    started = last_advance = clock()
    completed_pages = 0
    while True:
        now = clock()
        completed = heartbeat()
        if completed > completed_pages:
            completed_pages = completed
            last_advance = now
        remaining = min(timeout - (now - last_advance), total_timeout - (now - started))
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        try:
            process.communicate(request, timeout=min(remaining, 1))
            return
        except subprocess.TimeoutExpired:
            request = None
