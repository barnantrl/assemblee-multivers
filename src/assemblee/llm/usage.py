"""Compteur d'appels et de tokens par univers, avec plafond d'appels."""

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

# Prix en dollars par million de tokens (entrée, sortie), page tarifs Mistral, 12/2026.
PRICES_USD_PER_MTOKEN: dict[str, tuple[float, float]] = {
    "mistral-small-latest": (0.15, 0.60),
    "mistral-medium-3.5": (1.50, 7.50),
}
USD_TO_EUR = 0.86


class LLMCallLimitReached(Exception):
    """Le plafond d'appels LLM de l'univers est atteint."""


class UsageTracker(BaseCallbackHandler):
    """Callback LangChain : compte appels et tokens, refuse un appel au-delà du plafond."""

    # Sans cela, LangChain journalise l'exception au lieu de la propager.
    raise_error: bool = True

    def __init__(self, universe_id: str, model: str, max_calls: int) -> None:
        self.universe_id = universe_id
        self.model = model
        self.max_calls = max_calls
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        # Vérifié avant l'appel : un appel refusé ne coûte rien.
        if self.calls >= self.max_calls:
            raise LLMCallLimitReached(
                f"Plafond de {self.max_calls} appels LLM atteint ({self.universe_id})."
            )
        self.calls += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                usage = getattr(generation.message, "usage_metadata", None)
                if usage:
                    self.input_tokens += usage.get("input_tokens", 0)
                    self.output_tokens += usage.get("output_tokens", 0)

    def estimated_cost_eur(self) -> float | None:
        """Coût estimé en euros ; None si le prix du modèle est inconnu."""
        prices = PRICES_USD_PER_MTOKEN.get(self.model)
        if prices is None:
            return None
        price_in, price_out = prices
        usd = (
            self.input_tokens * price_in + self.output_tokens * price_out
        ) / 1_000_000
        return usd * USD_TO_EUR

    def usage(self) -> dict[str, Any]:
        """Appels, tokens et coût estimé, à écrire au journal."""
        return {
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_eur": self.estimated_cost_eur(),
        }

    def summary(self) -> str:
        """Résumé court pour la fin de séance."""
        cost = self.estimated_cost_eur()
        cost_text = "inconnu" if cost is None else f"{cost:.4f} €"
        return (
            f"{self.calls} appels LLM ({self.model}), "
            f"{self.input_tokens} tokens en entrée, {self.output_tokens} en sortie, "
            f"coût estimé : {cost_text}"
        )
