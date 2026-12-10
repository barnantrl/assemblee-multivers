"""Outils exposés aux agents (noms et descriptions en français) et lecture de leurs appels.

Un outil est décrit par un schéma Pydantic : son titre devient le nom de l'outil vu
par le modèle, sa docstring la description, et ses champs les arguments.
"""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assemblee.rules import Phase


class SpeakAction(BaseModel):
    """Prendre la parole en séance publique pour défendre la position de votre groupe sur le texte."""

    model_config = ConfigDict(title="parler_en_seance")

    texte: str = Field(
        description="Votre intervention, telle que prononcée dans l'hémicycle."
    )


class VoteAction(BaseModel):
    """Voter sur l'ensemble du texte au nom de votre groupe (le groupe vote en bloc)."""

    model_config = ConfigDict(title="voter")

    position: Literal["pour", "contre", "abstention"] = Field(
        description="Le vote du groupe : pour, contre ou abstention."
    )
    explication: str = Field(description="Une ou deux phrases expliquant ce vote.")


Action = SpeakAction | VoteAction

TOOLS_BY_PHASE: dict[Phase, type[BaseModel]] = {
    Phase.DEBATE: SpeakAction,
    Phase.FINAL_VOTE: VoteAction,
}


def tool_name(schema: type[BaseModel]) -> str:
    """Nom de l'outil tel que le voit le modèle."""
    return schema.model_config["title"]


@dataclass(frozen=True)
class ParsedCall:
    """Résultat de la lecture d'une réponse du modèle : une action ou un refus."""

    action: Action | None = None
    tool_call_id: str | None = None
    refusal: str | None = None


def _describe_errors(name: str, error: ValidationError) -> str:
    fields = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"]) or "?"
        problem = "manquant" if item["type"] == "missing" else "invalide"
        fields.append(f"« {field} » {problem}")
    return f"Arguments de {name} incorrects : {', '.join(fields)}."


def parse_tool_calls(tool_calls: list[dict[str, Any]], phase: Phase) -> ParsedCall:
    """Vérifie la forme de la réponse : un seul appel, au bon outil, avec des arguments valides."""
    schema = TOOLS_BY_PHASE.get(phase)
    if schema is None:
        return ParsedCall(refusal="Aucune action n'est possible dans cette phase.")
    expected = tool_name(schema)
    if not tool_calls:
        return ParsedCall(refusal=f"Vous devez agir en appelant l'outil {expected}.")
    if len(tool_calls) > 1:
        return ParsedCall(
            refusal=f"Une seule action à la fois : appelez {expected} une fois."
        )

    call = tool_calls[0]
    call_id = call.get("id")
    if call["name"] != expected:
        return ParsedCall(
            tool_call_id=call_id,
            refusal=f"L'outil {call['name']} n'est pas disponible maintenant : utilisez {expected}.",
        )
    try:
        action = schema.model_validate(call.get("args") or {})
    except ValidationError as error:
        return ParsedCall(
            tool_call_id=call_id, refusal=_describe_errors(expected, error)
        )
    return ParsedCall(action=action, tool_call_id=call_id)
