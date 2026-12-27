"""Operational progress receipts. Evidence and scan receipts remain authoritative."""

import json
from datetime import datetime, timezone
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

from app.core.performance import STAGES
from app.core.logging import safe_failure_diagnostic
from app.storage.intake import check_path, write_artifact

PROGRESS_IO = Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_progress(root, run_id):
    path = root / "workflow-progress" / f"{run_id.hex}.json"
    check_path(path)
    try:
        with PROGRESS_IO, path.open("rb") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


class WorkflowProgress:
    def __init__(self, root, run_id, *, recovery):
        self.directory = root / "workflow-progress"
        check_path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / f"{run_id.hex}.json"
        self.started = monotonic()
        self.active = []
        self.child_ms = []
        self.failure = None
        self.data = {
            "run_id": str(run_id), "status": "running", "stage": "queued",
            "detail": None, "started_at": utc_now(), "recovery": recovery, "pages": {},
            "extraction_jobs": 0, "last_update_at": utc_now(),
            "stages": {name: {"status": "pending", "duration_ms": None, "checkpoint_hits": 0}
                       for name in STAGES},
        }
        self.data["stages"]["evaluation"]["status"] = "independent"
        self.save()

    def snapshot(self):
        return {**self.data, "elapsed_ms": round((monotonic() - self.started) * 1000)}

    def save(self):
        self.data["last_update_at"] = utc_now()
        draft = self.path.with_name(f"{self.path.stem}.{uuid4().hex}.pending")
        check_path(self.path)
        write_artifact(draft, [json.dumps(self.snapshot(), allow_nan=False).encode()])
        # Windows can temporarily deny atomic replacement when
        # another process holds a file handle without delete sharing.
        # Preserve the verified draft and retry only permission errors.
        delays = (0.05, 0.10, 0.20, 0.40, 0.80, 1.00)
        for attempt in range(len(delays) + 1):
            try:
                with PROGRESS_IO:
                    check_path(draft)
                    check_path(self.path)
                    draft.replace(self.path)
                break
            except PermissionError:
                if attempt == len(delays):
                    raise
                sleep(delays[attempt])

    def activity(self, label):
        self.data["stage"] = label
        self.save()

    def record_failure(self, error):
        self.data["failure_diagnostic"] = safe_failure_diagnostic(error)
        self.save()

    def enter(self, number):
        name = STAGES[number - 1]
        self.active.append(name)
        self.child_ms.append(0)
        self.data["stages"][name]["status"] = "running"
        self.activity(name)

    def leave(self, duration_ms, failure):
        name = self.active.pop()
        stage = self.data["stages"][name]
        stage["duration_ms"] = round((stage["duration_ms"] or 0) + max(0, duration_ms - self.child_ms.pop()))
        if self.child_ms:
            self.child_ms[-1] += duration_ms
        if failure is None:
            stage["status"] = "complete"
        elif failure is self.failure:
            stage["status"] = "blocked"
        else:
            self.failure = failure
            stage["status"] = "failed"
            self.data["failed_stage"] = name
        self.activity(self.active[-1] if self.active else name)

    def metric(self, number, name, value):
        if name == "checkpoint_hits" and number and self.active:
            self.data["stages"][STAGES[number - 1]]["checkpoint_hits"] += 1
        elif number == 4 and name == "extraction_checkpoint_jobs_saved":
            self.data["extraction_jobs"] += value
            self.save()
        elif number == 4 and name == "extraction_checkpoint_jobs_resumed":
            self.data["extraction_jobs_reused"] = self.data.get("extraction_jobs_reused", 0) + value
            self.save()

    def pages(self, result):
        if getattr(result, "page_count", None) is None or not hasattr(result, "document_id"):
            return
        page = self.data["pages"].setdefault(str(result.document_id), {})
        page["total"] = result.page_count
        if self.active and self.active[-1] == "extraction":
            page["accounted"] = len(result.pages)
            page["extracted"] = sum(item.status == "extracted" for item in result.pages)
            page["blank"] = sum(item.status == "blank" for item in result.pages)
            page["partial"] = sum(item.status == "partial" for item in result.pages)
            page["failed"] = sum(item.status == "failed" for item in result.pages)

    def finish(self, status, stage, detail=None):
        if status == "interrupted":
            for item in self.data["stages"].values():
                if item["status"] == "running":
                    item["status"] = "interrupted"
        if status in {"failed", "held"}:
            for item in self.data["stages"].values():
                if item["status"] == "pending":
                    item["status"] = "blocked"
        self.data.update(status=status, stage=stage, detail=detail, finished_at=utc_now())
        self.save()
