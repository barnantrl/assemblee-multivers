"""État du graphe de séance."""

from typing import TypedDict

from assemblee.rules import Phase, VoteResult


class SessionState(TypedDict):
    universe_id: str
    session_id: str
    law_id: str
    phase: Phase
    speaking_order: list[str]
    # Groupes passés au débat, y compris ceux dont l'intervention a échoué.
    spoken: list[str]
    speeches: list[dict[str, str]]
    # Groupes passés au vote, y compris ceux dont le vote a échoué.
    voters: list[str]
    votes: dict[str, str]
    result: VoteResult | None


def initial_state(universe_id: str, session_id: str, law_id: str) -> SessionState:
    """État de départ d'une séance sur une loi."""
    return SessionState(
        universe_id=universe_id,
        session_id=session_id,
        law_id=law_id,
        phase=Phase.TABLING,
        speaking_order=[],
        spoken=[],
        speeches=[],
        voters=[],
        votes={},
        result=None,
    )
