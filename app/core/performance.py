"""Opt-in local performance summaries. Only numeric metrics and fixed labels leave a span."""

import json
import logging
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

STAGES = (
    "intake", "security", "preprocessing", "extraction", "reconstruction", "chunking",
    "storage", "indexing", "planning", "retrieval", "reasoning", "verification", "evaluation",
)
TRACE = ContextVar("performance_trace", default=None)
CURRENT = ContextVar("performance_stage", default=0)
LIVE = ContextVar("workflow_progress", default=None)
WALL_CLOCK = ContextVar("performance_wall_clock", default=None)


class StageClock:
    """Assign each instant of serial workflow time to one stage."""

    def __init__(self, started):
        self.started = started
        self.stage = 0
        self.elapsed = [0.0] * (len(STAGES) + 1)

    def switch(self, stage, now):
        previous = self.stage
        self.elapsed[previous] += now - self.started
        self.started = now
        self.stage = stage
        return previous


def enabled():
    return os.environ.get("DOCINTEL_PERFORMANCE_TRACE") == "1"


def record(metric, value=1, *, stage=None):
    live = LIVE.get()
    trace = TRACE.get()
    if live is None and trace is None:
        return
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return
    number = CURRENT.get() if stage is None else stage
    if live is not None:
        live.metric(number, metric, value)
    if trace is None:
        return
    # 00 is shared infrastructure outside a specific stage. It is never attributed to a stage.
    data = trace["stages"][f"{number:02d}"]["metrics"].setdefault(metric, {"count": 0, "sum": 0, "max": 0})
    data["count"] += 1
    data["sum"] += value
    data["max"] = max(value, data["max"])


@contextmanager
def span(stage, metric):
    if TRACE.get() is None:
        yield
        return
    token = CURRENT.set(stage) if stage is not None else None
    started = perf_counter()
    clock = WALL_CLOCK.get() if stage is not None else None
    previous = clock.switch(stage, started) if clock is not None else None
    try:
        yield
    except BaseException:
        record(metric + "_errors")
        raise
    finally:
        finished = perf_counter()
        if clock is not None:
            clock.switch(previous, finished)
        record(metric + "_ms", (finished - started) * 1000)
        if token is not None:
            CURRENT.reset(token)


def measured(stage, metric):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            live = LIVE.get()
            visible = live is not None and stage and metric in {
                "stage", "graph_projection", "plan_lookup", "verify_finding", "commit_verdict",
            }
            if not visible:
                with span(stage, metric):
                    return function(*args, **kwargs)
            token = CURRENT.set(stage)
            started = perf_counter()
            failure = None
            try:
                live.enter(stage)
                with span(stage, metric):
                    result = function(*args, **kwargs)
                if stage in {3, 4}:
                    live.pages(result)
                return result
            except BaseException as exc:
                failure = exc
                raise
            finally:
                CURRENT.reset(token)
                live.leave((perf_counter() - started) * 1000, failure)
        return call
    return decorate


class TreeMemory:
    """Sample summed RSS for the process and descendants, excluding external services."""

    def __init__(self):
        self.stop = Event()
        self.peak = None
        self.samples = 0
        self.incomplete_samples = 0
        self.min_host_available = None
        self.peak_swap_used = None
        self.min_system_commit_headroom = None
        self.cpu_percent_sum = 0.0
        self.max_sample_gap_ms = 0.0
        self.last_sample_at = perf_counter()
        self.thread = Thread(target=self.sample, daemon=True, name="performance-memory")

    def sample(self):
        import psutil
        from app.core.compute import windows_commit_bytes

        root = psutil.Process()
        psutil.cpu_percent()
        while not self.stop.is_set():
            now = perf_counter()
            self.observe_tick(now)
            total = 0
            incomplete = False
            for process in (root, *root.children(recursive=True)):
                try:
                    total += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    incomplete = True
            self.peak = max(self.peak or 0, total)
            try:
                available = psutil.virtual_memory().available
                self.min_host_available = (available if self.min_host_available is None
                                           else min(available, self.min_host_available))
                self.peak_swap_used = max(self.peak_swap_used or 0, psutil.swap_memory().used)
                commit, limit = windows_commit_bytes()
                if commit is not None and limit is not None:
                    remaining = max(0, limit - commit)
                    self.min_system_commit_headroom = min(
                        self.min_system_commit_headroom if self.min_system_commit_headroom is not None else remaining,
                        remaining,
                    )
                self.cpu_percent_sum += psutil.cpu_percent()
            except (OSError, psutil.Error):
                incomplete = True
            self.samples += 1
            self.incomplete_samples += incomplete
            self.stop.wait(.25)


    def observe_tick(self, now):
        self.max_sample_gap_ms = max(self.max_sample_gap_ms, (now - self.last_sample_at) * 1000)
        self.last_sample_at = now


@contextmanager
def trace_attempt(root, kind):
    if not enabled() or TRACE.get() is not None:
        yield
        return
    trace = {"version": 2, "kind": kind, "outcome": "returned",
             "stages": {f"{index:02d}": {"name": name, "metrics": {}}
                        for index, name in enumerate(("shared", *STAGES))}}
    token = TRACE.set(trace)
    memory = TreeMemory()
    started = perf_counter()
    clock = StageClock(started)
    clock_token = WALL_CLOCK.set(clock)
    memory.thread.start()
    try:
        yield trace
    except BaseException:
        trace["outcome"] = "raised"
        raise
    finally:
        TRACE.reset(token)
        finished = perf_counter()
        WALL_CLOCK.reset(clock_token)
        clock.switch(0, finished)
        trace["wall_ms"] = (finished - started) * 1000
        for index, elapsed in enumerate(clock.elapsed):
            trace["stages"][f"{index:02d}"]["exclusive_wall_ms"] = elapsed * 1000
        memory.stop.set()
        memory.thread.join(timeout=1)
        memory.observe_tick(finished)
        trace["memory"] = {
            "peak_sampled_tree_rss_bytes": memory.peak, "samples": memory.samples,
            "incomplete_samples": memory.incomplete_samples,
            "min_sampled_host_available_bytes": memory.min_host_available,
            "peak_sampled_host_swap_used_bytes": memory.peak_swap_used,
            "min_sampled_system_commit_headroom_bytes": memory.min_system_commit_headroom,
            "mean_sampled_host_cpu_percent": memory.cpu_percent_sum / memory.samples if memory.samples else None,
            "max_sample_gap_ms": memory.max_sample_gap_ms,
        }
        trace["timing_interrupted"] = memory.max_sample_gap_ms >= 10_000
        publish(root, trace)


def publish(root, trace):
    from app.core.exceptions import StorageError
    from app.storage.intake import check_path, write_artifact

    try:
        target = root / "performance"
        check_path(target)
        target.mkdir(parents=True, exist_ok=True)
        draft = target / f"{uuid4().hex}.pending"
        write_artifact(draft, [json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()])
        draft.replace(draft.with_suffix(".json"))
    except (OSError, StorageError, ValueError):
        logging.getLogger(__name__).warning("Performance summary could not be saved.")


def instrument_database(engine):
    """Capture query counts and timing without reading SQL, parameters or result rows."""
    from sqlalchemy import event

    @event.listens_for(engine, "before_cursor_execute")
    def before(connection, cursor, statement, parameters, context, executemany):
        if TRACE.get() is not None:
            context.docintel_perf_start = perf_counter()
            record("db_batch_statements" if executemany else "db_single_statements")

    def finish(context):
        started = getattr(context, "docintel_perf_start", None)
        if started is not None:
            record("db_execution_ms", (perf_counter() - started) * 1000)

    @event.listens_for(engine, "after_cursor_execute")
    def after(connection, cursor, statement, parameters, context, executemany):
        finish(context)

    @event.listens_for(engine, "handle_error")
    def failure(exception_context):
        finish(exception_context.execution_context)
        record("db_errors")

    @event.listens_for(engine, "commit")
    def commit(connection):
        record("db_commit_attempts")

    @event.listens_for(engine, "rollback")
    def rollback(connection):
        record("db_rollback_attempts")
