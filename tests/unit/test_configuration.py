import pytest
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, Settings, load_settings
from app.core.exceptions import ConfigurationError


def test_dotenv_loads_typed_settings_and_takes_precedence(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "APP_ENV=test\nREQUEST_TIMEOUT_SECONDS=12.5\nGROQ_API_KEY=fixture-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GROQ_API_KEY", "older-process-key")
    settings = Settings(_env_file=dotenv)

    assert settings.app_env == "test"
    assert settings.request_timeout_seconds == 12.5
    assert settings.groq_api_key.get_secret_value() == "fixture-key"


def test_missing_dotenv_allows_foundation_without_secrets(tmp_path, monkeypatch):
    for name in ("GROQ_API_KEY", "POSTGRES_PASSWORD", "NEO4J_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=tmp_path / "absent.env")

    assert settings.groq_api_key is None
    assert settings.postgres_password is None
    assert settings.neo4j_password is None
    assert settings.groq_model == "openai/gpt-oss-120b"


@pytest.mark.parametrize("override", [
    {"postgres_port": 65536},
    {"request_timeout_seconds": 0},
    {"retry_limit": -1},
    {"max_attachment_bytes": 2, "max_email_bytes": 1},
])
def test_invalid_limits_and_ports_are_rejected(override):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **override)


def test_configuration_exception_does_not_echo_invalid_value(monkeypatch):
    monkeypatch.setattr(
        "app.core.config.Settings", lambda: Settings(_env_file=None, postgres_port="private-value")
    )
    with pytest.raises(ConfigurationError) as raised:
        load_settings()

    assert "private-value" not in str(raised.value)
    assert raised.value.__suppress_context__


def test_configuration_representation_masks_secrets():
    secret_values = {
        "groq_api_key": "synthetic-groq-credential",
        "postgres_password": "synthetic-db-credential",
        "neo4j_password": "synthetic-graph-credential",
    }
    settings = Settings(_env_file=None, **secret_values)

    for secret in secret_values.values():
        assert secret not in repr(settings)
        assert secret not in str(settings)
        assert secret not in settings.model_dump_json()


def test_storage_paths_resolve_under_configured_root_without_creating_it(tmp_path):
    base = tmp_path / "managed"
    settings = Settings(_env_file=None, data_dir=base, evidence_dir="outputs/evidence")

    assert settings.data_dir == base
    assert settings.originals_dir == base / "originals"
    assert settings.quarantine_dir == base / "quarantine"
    assert settings.processed_dir == base / "processed"
    assert settings.manifests_dir == base / "manifests"
    assert settings.evidence_dir == base / "outputs" / "evidence"
    assert not base.exists()


@pytest.mark.parametrize("override", [
    {"originals_dir": "../escape"},
    {"quarantine_dir": "originals/nested"},
    {"data_dir": PROJECT_ROOT / "assessment"},
    {"data_dir": PROJECT_ROOT / "tests"},
    {"data_dir": PROJECT_ROOT / "tests" / "references"},
])
def test_storage_rejects_escapes_overlaps_and_protected_paths(override):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **override)
