"""Types communs aux règles du jeu."""

from dataclasses import dataclass
from enum import StrEnum


class Phase(StrEnum):
    """Phases d'une séance (semaine 1)."""

    TABLING = "tabling"
    DEBATE = "debate"
    FINAL_VOTE = "final_vote"
    RESULT = "result"


@dataclass(frozen=True)
class Decision:
    """Verdict du moteur sur une action ; la raison d'un refus est montrée à l'agent."""

    allowed: bool
    reason: str | None = None

    @classmethod
    def ok(cls) -> "Decision":
        return cls(allowed=True)

    @classmethod
    def refuse(cls, reason: str) -> "Decision":
        return cls(allowed=False, reason=reason)
