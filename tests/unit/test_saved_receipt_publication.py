import pytest

from app.core.exceptions import StorageError
from app.reconstruction import publication
from app.reconstruction.service import FinancialReviewCheckpoint, save_financial_review_checkpoint
from app.schemas.extracted_pdf import Attempt


def test_canonical_receipt_conflict_is_rejected_without_replacement(tmp_path):
    target = tmp_path / "revision"
    read = lambda path: (path / "manifest.json").read_bytes()
    assert not publication.require_same_receipt(target, b"expected", read)
    target.mkdir()
    (target / "manifest.json").write_bytes(b"existing")
    assert publication.require_same_receipt(target, b"existing", read)
    with pytest.raises(StorageError, match="conflicting evidence"):
        publication.require_same_receipt(target, b"expected", read)
    assert read(target) == b"existing"


def test_review_replay_selects_only_exact_verified_jobs_and_preserves_existing(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "destination"
    pdf, crop = "a" * 64, "b" * 64
    bbox = (0, 0, 1, 1)
    job = {"key": "cell", "bbox": bbox, "artifact": {"name": "p1-raw.png", "sha256": crop}}
    attempt = Attempt(tool="Tesseract", status="extracted", scope_id="cell", scope_bbox=bbox,
                      input_artifact_sha256=crop, version="synthetic")
    readings = [{"kind": "text", "raw_text": "(450)", "bbox": list(bbox)}]
    store = FinancialReviewCheckpoint(source, pdf)
    store.save_batch("review", "Tesseract", [job], {"cell": (attempt, readings)}, "engine")
    monkeypatch.setattr(publication, "model_fingerprint", lambda *_: "engine")
    replay = publication.SavedReviewReplay(None, source)
    options = dict(checkpoint=FinancialReviewCheckpoint(destination, pdf), phase="review")
    moved = {**job, "bbox": (0, 0, 1, 2)}
    assert replay.dispatch_reviews(tmp_path, {"Tesseract": [moved]}, pdf, 1, **options) == {}
    assert replay.validated == {}
    assert replay.dispatch_reviews(tmp_path, {"Tesseract": [job]}, pdf, 1, **options) == {
        "cell": (attempt, readings),
    }
    fingerprint, = replay.validated
    proof = replay.validated[fingerprint]
    assert save_financial_review_checkpoint(destination, fingerprint, proof, preserve_existing=True)
    published = destination / f"{fingerprint}.json"
    initial = published.read_bytes()
    assert not save_financial_review_checkpoint(destination, fingerprint, {}, preserve_existing=True)
    assert published.read_bytes() == initial


def test_replay_comparison_only_ignores_missing_empty_worker_diagnostics():
    failed = {"attempt": {"status": "empty"}, "text": "", "readings": []}
    missing = {"retry": None, "verification_state": "not_reviewed", "bbox": [0, 0, 1, 1]}
    saved = {**missing, "retry": failed, "verification_state": "review_failed_or_blank", "bbox": (0, 0, 1, 1)}
    compare = publication.comparable_check
    assert compare(saved) == compare(missing)
    assert compare({**saved, "bbox": (0, 0, 1, 2)}) != compare(missing)
    for status, readings in (("extracted", []), ("failed", [{"raw_text": "-12"}])):
        evidence = {**failed, "readings": readings, "attempt": {"status": status}}
        assert compare({**saved, "retry": evidence}) != compare(missing)
