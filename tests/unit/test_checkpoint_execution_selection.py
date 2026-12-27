from hashlib import sha256
from types import SimpleNamespace

import pytest

from app.extraction import service as svc


@pytest.fixture
def recovery_context(tmp_path, monkeypatch):
    class Settings:
        compute_device = "cuda"

        def model_copy(self, *, update):
            return SimpleNamespace(**update)

    settings = Settings()

    identity = {
        "run_id": "test-run",
        "document_id": "test-document",
        "pdf_sha256": "a" * 64,
        "analysis_sha256": "b" * 64,
        "revision": "c" * 64,
    }

    revision = identity["revision"]
    meta_dir = tmp_path / f"ckpt-{revision[:16]}" / "meta"
    meta_dir.mkdir(parents=True)

    def fingerprint(config, *args):
        return sha256(
            repr((config.compute_device, args)).encode()
        ).hexdigest()

    monkeypatch.setattr(
        svc, "extraction_config_fingerprint", fingerprint
    )

    cpu = settings.model_copy(
        update={"compute_device": "cpu"}
    )

    meta = {
        "format": svc.CHECKPOINT_FORMAT,
        "config_fingerprint": fingerprint(
            cpu,
            identity["run_id"],
            identity["document_id"],
            identity["pdf_sha256"],
            identity["analysis_sha256"],
            identity["revision"],
            svc.EXTRACTION_REVISION,
        ),
        "identity": dict(identity),
    }

    return settings, tmp_path, revision, identity, meta


def install_meta(monkeypatch, meta):
    import json

    monkeypatch.setattr(
        svc,
        "read_checked_manifest",
        lambda path: json.dumps(meta).encode(),
    )


def test_matching_cpu_checkpoint(
    recovery_context, monkeypatch
):
    settings, root, revision, identity, meta = recovery_context
    install_meta(monkeypatch, meta)

    selected = svc.select_checkpoint_execution_settings(
        settings, root, revision, identity
    )

    assert selected.compute_device == "cpu"
    assert settings.compute_device == "cuda"
    assert selected is not settings


@pytest.mark.parametrize(
    "field",
    [
        "run_id",
        "document_id",
        "pdf_sha256",
        "analysis_sha256",
        "revision",
    ],
)
def test_wrong_identity_rejected(
    recovery_context, monkeypatch, field
):
    settings, root, revision, identity, meta = recovery_context
    meta["identity"][field] = "different"
    install_meta(monkeypatch, meta)

    assert svc.select_checkpoint_execution_settings(
        settings, root, revision, identity
    ) is settings


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", -1),
        ("config_fingerprint", "invalid"),
    ],
)
def test_incompatible_metadata(
    recovery_context, monkeypatch, field, value
):
    settings, root, revision, identity, meta = recovery_context
    meta[field] = value
    install_meta(monkeypatch, meta)

    assert svc.select_checkpoint_execution_settings(
        settings, root, revision, identity
    ) is settings


def test_new_document_keeps_cuda(
    recovery_context, tmp_path
):
    settings, _, revision, identity, _ = recovery_context

    assert svc.select_checkpoint_execution_settings(
        settings, tmp_path / "new", revision, identity
    ) is settings


def test_corrupted_manifest(
    recovery_context, monkeypatch
):
    settings, root, revision, identity, _ = recovery_context

    def invalid(path):
        raise ValueError("Invalid manifest")

    monkeypatch.setattr(
        svc, "read_checked_manifest", invalid
    )

    assert svc.select_checkpoint_execution_settings(
        settings, root, revision, identity
    ) is settings


def test_cpu_configuration_unchanged(recovery_context):
    settings, root, revision, identity, _ = recovery_context

    cpu = settings.model_copy(
        update={"compute_device": "cpu"}
    )

    assert svc.select_checkpoint_execution_settings(
        cpu, root, revision, identity
    ) is cpu
