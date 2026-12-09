"""Tests de la couche LLM, uniquement avec le faux modèle : aucun appel réseau."""

import pytest
from langchain_core.messages import AIMessage
from langchain_mistralai import ChatMistralAI
from pydantic import SecretStr

from assemblee.config import Settings
from assemblee.llm import (
    LLMCallLimitReached,
    ScriptedChatModel,
    UsageTracker,
    make_chat_model,
)


def fake_settings(**overrides) -> Settings:
    return Settings(_env_file=None, llm_provider="fake", **overrides)


def reply(text: str, input_tokens: int = 10, output_tokens: int = 5) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def test_factory_builds_mistral_without_calling_it():
    settings = Settings(
        _env_file=None, llm_provider="mistral", mistral_api_key=SecretStr("cle-factice")
    )
    model = make_chat_model(settings)
    assert isinstance(model, ChatMistralAI)
    assert model.model == "mistral-small-latest"
    assert model.max_tokens == 400


def test_factory_builds_fake_model():
    model = make_chat_model(fake_settings(), fake_responses=["bonjour"])
    assert isinstance(model, ScriptedChatModel)
    assert model.invoke("salut").content == "bonjour"


def test_fake_model_requires_responses():
    with pytest.raises(ValueError):
        make_chat_model(fake_settings())


def test_fake_model_returns_scripted_tool_call():
    scripted = AIMessage(
        content="",
        tool_calls=[{"name": "voter", "args": {"position": "pour"}, "id": "appel-1"}],
    )
    model = make_chat_model(fake_settings(), fake_responses=[scripted])
    answer = model.bind_tools([]).invoke("Votez.")
    assert answer.tool_calls[0]["name"] == "voter"
    assert answer.tool_calls[0]["args"] == {"position": "pour"}


def test_tracker_counts_calls_and_tokens():
    tracker = UsageTracker("univers-1", "mistral-small-latest", max_calls=10)
    model = make_chat_model(
        fake_settings(),
        fake_responses=[reply("a", 100, 20), reply("b", 50, 10)],
        callbacks=[tracker],
    )
    model.invoke("1")
    model.invoke("2")
    assert tracker.calls == 2
    assert tracker.input_tokens == 150
    assert tracker.output_tokens == 30


def test_tracker_stops_at_call_limit():
    tracker = UsageTracker("univers-1", "mistral-small-latest", max_calls=2)
    model = make_chat_model(
        fake_settings(),
        fake_responses=[reply("a"), reply("b"), reply("c")],
        callbacks=[tracker],
    )
    model.invoke("1")
    model.invoke("2")
    with pytest.raises(LLMCallLimitReached):
        model.invoke("3")
    assert tracker.calls == 2


def test_estimated_cost():
    tracker = UsageTracker("univers-1", "mistral-medium-3.5", max_calls=10)
    tracker.input_tokens = 1_000_000
    tracker.output_tokens = 1_000_000
    assert tracker.estimated_cost_eur() == pytest.approx((1.50 + 7.50) * 0.86)
    assert "€" in tracker.summary()


def test_unknown_model_cost():
    tracker = UsageTracker("univers-1", "modele-inconnu", max_calls=10)
    assert tracker.estimated_cost_eur() is None
    assert "inconnu" in tracker.summary()
