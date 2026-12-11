from types import SimpleNamespace

import pytest

from scripts import run_document_ticket


def test_readback_can_write_to_private_runtime_evidence(tmp_path, monkeypatch):
    root = tmp_path / "evidence"
    output = root / "test-run"
    run_id = "00000000-0000-0000-0000-000000000001"
    settings = SimpleNamespace(evidence_dir=root, intake_api_key=SimpleNamespace(get_secret_value=lambda: "test"))
    monkeypatch.setattr(run_document_ticket, "load_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["run_document_ticket", "readback", "--run-id", run_id, "--output", str(output)])

    class Client:
        def __init__(self, **options):
            assert options["base_url"].startswith("http://127.0.0.1:")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, path, headers):
            assert path == f"/workflow/{run_id}" and headers["Authorization"] == "Bearer test"
            return SimpleNamespace(is_success=True, status_code=200, json=lambda: {"run_id": run_id})

    monkeypatch.setattr(run_document_ticket.httpx, "Client", Client)
    assert run_document_ticket.main() == 0
    assert (output / "readback-http-200.json").is_file()


def test_readback_refuses_unrelated_storage(tmp_path, monkeypatch):
    settings = SimpleNamespace(evidence_dir=tmp_path / "evidence")
    monkeypatch.setattr(run_document_ticket, "load_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["run_document_ticket", "readback", "--output", str(tmp_path / "private")])
    with pytest.raises(SystemExit, match="2"):
        run_document_ticket.main()
