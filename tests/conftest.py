"""Outils partagés des tests."""

from datetime import UTC, datetime

from assemblee.events.log import Event, EventType, NewEvent


class InMemoryEventLog:
    """Journal en mémoire, même interface que EventLog : les tests de graphe se passent de Postgres."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def append(self, event: NewEvent) -> Event:
        stored = Event(
            **event.model_dump(), id=len(self.events) + 1, created_at=datetime.now(UTC)
        )
        self.events.append(stored)
        return stored

    def read(
        self,
        universe_id: str,
        session_id: str | None = None,
        event_type: EventType | None = None,
        actor: str | None = None,
    ) -> list[Event]:
        return [
            e
            for e in self.events
            if e.universe_id == universe_id
            and (session_id is None or e.session_id == session_id)
            and (event_type is None or e.event_type == event_type)
            and (actor is None or e.actor == actor)
        ]
