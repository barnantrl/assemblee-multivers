"""Tests de la configuration (le vrai .env n'est jamais lu)."""

import pytest
from pydantic import ValidationError

from assemblee.config import get_settings

ENV_VARS = [
    "UNIVERSE_ID",
    "SEED",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "MAX_LLM_CALLS",
    "MISTRAL_API_KEY",
    "WORLD_DIR",
    "LAWS",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_with_fake_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    settings = get_settings(env_file=None)
    assert settings.universe_id == "univers-1"
    assert settings.seed == 42
    assert settings.llm_model == "mistral-small-latest"
    assert settings.mistral_api_key is None
    assert settings.laws == []


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("UNIVERSE_ID", "univers-7")
    monkeypatch.setenv("SEED", "123")
    monkeypatch.setenv("MAX_LLM_CALLS", "5")
    monkeypatch.setenv("LAWS", "loi-a, loi-b")
    settings = get_settings(env_file=None)
    assert settings.universe_id == "univers-7"
    assert settings.seed == 123
    assert settings.max_llm_calls == 5
    assert settings.laws == ["loi-a", "loi-b"]


def test_mistral_requires_api_key():
    with pytest.raises(ValidationError, match="MISTRAL_API_KEY"):
        get_settings(env_file=None)


def test_api_key_is_hidden(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "cle-secrete-de-test")
    settings = get_settings(env_file=None)
    assert "cle-secrete-de-test" not in repr(settings)
    assert settings.mistral_api_key.get_secret_value() == "cle-secrete-de-test"
