"""Fabrique du modèle de chat : Mistral (vraie API) ou faux modèle scripté (tests)."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_mistralai import ChatMistralAI

from assemblee.config import Settings


class ScriptedChatModel(GenericFakeChatModel):
    """Faux modèle qui renvoie des réponses écrites à l'avance, appels d'outils compris."""

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        **kwargs: Any,
    ) -> "ScriptedChatModel":
        # Les réponses sont déjà scriptées : les outils ne changent rien.
        return self


def make_chat_model(
    settings: Settings,
    *,
    fake_responses: Iterable[AIMessage | str] | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Construit le modèle de chat décrit par la configuration."""
    if settings.llm_provider == "fake":
        if fake_responses is None:
            raise ValueError(
                "Le faux modèle demande des réponses scriptées (fake_responses)."
            )
        return ScriptedChatModel(messages=iter(fake_responses), callbacks=callbacks)

    # Appel direct à l'API Mistral (endpoint par défaut), sans passerelle.
    return ChatMistralAI(
        model=settings.llm_model,
        api_key=settings.mistral_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        random_seed=settings.seed,
        callbacks=callbacks,
    )
