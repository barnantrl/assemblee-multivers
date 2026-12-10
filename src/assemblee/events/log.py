"""Journal d'événements : la vérité de la simulation.

Ajout seul : ce module n'offre qu'écriture et lecture, jamais de mise à jour
ni de suppression.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel
from sqlalchemy import Engine, create_engine, insert, select

from assemblee.events.schema import events


class EventType(StrEnum):
    """Types d'événements (semaine 1)."""

    LAW_TABLED = "law_tabled"
    SPEAKING_ORDER = "speaking_order"
    SPEECH = "speech"
    VOTE = "vote"
    VOTE_RESULT = "vote_result"
    ACTION_REFUSED = "action_refused"
    SESSION_COST = "session_cost"


class NewEvent(BaseModel):
    """Événement à écrire."""

    universe_id: str
    session_id: str
    phase: str
    event_type: EventType
    actor: str
    recipient: str | None = None
    content: dict[str, Any]


class Event(NewEvent):
    """Événement relu depuis le journal."""

    id: int
    created_at: datetime


def make_engine(database_url: str) -> Engine:
    return create_engine(database_url)


class EventLog:
    """Accès au journal : append et read uniquement."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def append(self, event: NewEvent) -> Event:
        """Écrit un événement et le renvoie avec son id et son horodatage."""
        statement = (
            insert(events)
            .values(**event.model_dump())
            .returning(events.c.id, events.c.created_at)
        )
        with self._engine.begin() as connection:
            row = connection.execute(statement).one()
        return Event(**event.model_dump(), id=row.id, created_at=row.created_at)

    def read(
        self,
        universe_id: str,
        session_id: str | None = None,
        event_type: EventType | None = None,
        actor: str | None = None,
    ) -> list[Event]:
        """Événements d'un univers, filtrés, dans l'ordre d'écriture."""
        statement = select(events).where(events.c.universe_id == universe_id)
        if session_id is not None:
            statement = statement.where(events.c.session_id == session_id)
        if event_type is not None:
            statement = statement.where(events.c.event_type == event_type)
        if actor is not None:
            statement = statement.where(events.c.actor == actor)
        with self._engine.connect() as connection:
            rows = connection.execute(statement.order_by(events.c.id)).mappings()
            return [Event(**row) for row in rows]
