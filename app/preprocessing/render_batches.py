"""Verified batch receipts in an unpublished, revision-owned analysis directory."""

from contextlib import ExitStack, contextmanager
import errno
import json
import os
import re
import shutil
from hashlib import sha256

from app.core.exceptions import StorageError
from app.schemas.intake import Integrity
from app.schemas.pdf_analysis import DISK_RESERVE_BYTES, RENDER_BATCH_PAGES, PageAnalysis
from app.storage.intake import check_path, intake_lock, verified_artifact

CHECKPOINT_BYTES = 16 * 1024**2
PAGE_ARTIFACT = re.compile(r"p([1-9][0-9]*)-(?:raw|upright|prepared|r[1-9][0-9]*-crop)\.png")


class RenderStoragePause(Exception):
    """Retry after correcting the resource constraint."""


@contextmanager
def render_stage_lock(stage):
    """Serialize changes even when an interrupted caller leaves its child alive."""
    lock = stage.with_name(f"{stage.name}.worker.lock")
    with ExitStack() as stack:
        try:
            stack.enter_context(intake_lock(lock))
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise RenderStoragePause("pdf_analysis_stage_busy") from None
        yield


def require_disk_space(root, size):
    if shutil.disk_usage(root).free < size + DISK_RESERVE_BYTES:
        raise RenderStoragePause("pdf_analysis_disk_headroom")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def batch_summary(pages):
    return {
        "first_page": pages[0]["page_number"], "last_page": pages[-1]["page_number"],
        "size_bytes": sum(asset["size_bytes"] for page in pages for asset in page["artifacts"]),
    }


class RenderJournal:
    def __init__(self, root, request):
        self.root = root
        self.identity = sha256(encoded(request)).hexdigest()
        self.document_id = request["document_id"].replace("-", "")

    def load(self, page_count, batch_limit, retained_limit):
        pages, batches, names = [], [], set()
        retained = 0
        for index, path in enumerate(sorted(self.root.glob("render-batch-*.json")), 1):
            if path.name != f"render-batch-{index:05d}.json":
                raise StorageError("Analysis checkpoint sequence differs")
            check_path(path)
            with path.open("rb") as handle:
                raw = handle.read(CHECKPOINT_BYTES + 1)
            if len(raw) > CHECKPOINT_BYTES:
                raise StorageError("Analysis checkpoint exceeds its limit")
            receipt = json.loads(raw)
            payload = receipt["payload"]
            if (receipt["sha256"] != sha256(encoded(payload)).hexdigest() or payload["identity"] != self.identity
                    or not 1 <= len(payload["pages"]) <= RENDER_BATCH_PAGES):
                raise StorageError("Analysis checkpoint identity differs")
            verified = []
            for item in payload["pages"]:
                page = PageAnalysis.model_validate(item)
                number = len(pages) + len(verified) + 1
                if (number > page_count or
                        (page.page_index, page.page_number, page.page_id) != (
                            number-1, number, f"{self.document_id}:{number}")):
                    raise StorageError("Analysis checkpoint page census differs")
                page_names = set()
                for asset in page.artifacts:
                    match = PAGE_ARTIFACT.fullmatch(asset.name)
                    if not match or int(match[1]) != number or asset.name in names:
                        raise StorageError("Analysis checkpoint artifact census differs")
                    names.add(asset.name)
                    page_names.add(asset.name)
                    with verified_artifact(self.root / asset.name,
                                           Integrity(sha256=asset.sha256, size_bytes=asset.size_bytes)):
                        pass
                for region_index, region in enumerate(page.regions, 1):
                    if (region.region_id != f"{page.page_id}:{region_index}"
                            or (region.crop and region.crop not in page_names)):
                        raise StorageError("Analysis checkpoint region provenance differs")
                verified.append(page.model_dump(mode="json"))
            summary = batch_summary(verified)
            retained += summary["size_bytes"]
            if summary["size_bytes"] > batch_limit or retained > retained_limit:
                raise StorageError("Analysis checkpoint exceeds artifact budgets")
            pages.extend(verified)
            batches.append(summary)

        # Only worker-owned files beyond the verified prefix can be discarded.
        for path in self.root.iterdir():
            match = PAGE_ARTIFACT.fullmatch(path.name)
            if match and path.name not in names:
                if not len(pages) < int(match[1]) <= page_count:
                    raise StorageError("Unexpected artifact in the analysis checkpoint")
                check_path(path)
                path.unlink()
            elif re.fullmatch(r"render-batch-[0-9]{5}\.tmp", path.name):
                check_path(path)
                path.unlink()
        return pages, batches, retained

    def save(self, number, pages):
        payload = {"identity": self.identity, "pages": pages}
        data = encoded({"payload": payload, "sha256": sha256(encoded(payload)).hexdigest()})
        if len(data) > CHECKPOINT_BYTES:
            raise RenderStoragePause("pdf_analysis_manifest_budget_exceeded")
        require_disk_space(self.root, len(data))
        draft = self.root / f"render-batch-{number:05d}.tmp"
        target = draft.with_suffix(".json")
        check_path(draft)
        check_path(target)
        if target.exists():
            raise StorageError("Analysis checkpoint already published")
        with draft.open("xb") as output:
            if output.write(data) != len(data):
                raise StorageError("Analysis checkpoint write was incomplete")
            output.flush()
            os.fsync(output.fileno())
        draft.rename(target)
