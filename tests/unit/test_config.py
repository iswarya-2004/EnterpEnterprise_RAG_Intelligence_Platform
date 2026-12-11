import pytest
from pydantic import ValidationError

from rag.config import Settings


def test_database_url_is_required(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:1/d")
    monkeypatch.setenv("DB_STATEMENT_TIMEOUT_MS", "1234")
    s = Settings(_env_file=None)
    assert s.db_statement_timeout_ms == 1234


def test_unknown_environment_rejected(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:1/d")
    monkeypatch.setenv("ENVIRONMENT", "staging-typo")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
