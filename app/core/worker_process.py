"""Bound worker lifetime, including Windows virtual-environment launcher children."""

import subprocess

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


def run_worker_process(command, env, stage, request, timeout):
    with subprocess.Popen(command, cwd=stage, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as process:
        try:
            process.communicate(request, timeout=timeout)
        except BaseException:
            terminate_process_tree(process)
            process.communicate(timeout=10)
            raise
        return process.returncode
