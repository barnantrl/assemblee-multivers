"""Tests du journal d'événements, sur la base Postgres de test."""

import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from assemblee.events import EventLog, EventType, NewEvent, init_schema
from assemblee.events.schema import events

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://assemblee:assemblee@localhost:5432/assemblee_test",
)


def _unavailable(reason: str) -> None:
    if os.environ.get("REQUIRE_DB") == "1":
        pytest.fail(f"Postgres requis (REQUIRE_DB=1) : {reason}")
    pytest.skip(f"Postgres injoignable, tests du journal ignorés : {reason}")


@pytest.fixture(scope="module")
def engine():
    url = make_url(TEST_DATABASE_URL)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": url.database},
            ).scalar()
            if not exists:
                connection.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as exc:
        _unavailable(str(exc.orig).splitlines()[0])
    finally:
        admin.dispose()

    test_engine = create_engine(url)
    # Base de test : on repart d'une table vide à chaque lancement.
    events.drop(test_engine, checkfirst=True)
    init_schema(test_engine)
    yield test_engine
    test_engine.dispose()


@pytest.fixture
def log(engine) -> EventLog:
    return EventLog(engine)


@pytest.fixture
def universe_id() -> str:
    # Un univers par test : isolement sans rien supprimer.
    return f"test-{uuid.uuid4()}"


def make_event(universe_id: str, **overrides) -> NewEvent:
    values = {
        "universe_id": universe_id,
        "session_id": "seance-1",
        "phase": "debat",
        "event_type": EventType.SPEECH,
        "actor": "gauche",
        "content": {"texte": "Nous voterons contre ce texte."},
    }
    values.update(overrides)
    return NewEvent(**values)


def test_append_returns_id_and_timestamp(log, universe_id):
    event = log.append(
        make_event(universe_id, content={"texte": "Égalité, fraternité : « oui »"})
    )
    assert event.id > 0
    assert event.created_at.tzinfo is not None
    [stored] = log.read(universe_id)
    assert stored == event
    assert stored.content == {"texte": "Égalité, fraternité : « oui »"}


def test_read_keeps_insertion_order(log, universe_id):
    for actor in ["centre", "droite", "gauche"]:
        log.append(make_event(universe_id, actor=actor))
    events_read = log.read(universe_id)
    assert [e.actor for e in events_read] == ["centre", "droite", "gauche"]
    assert [e.id for e in events_read] == sorted(e.id for e in events_read)


def test_read_filters(log, universe_id):
    log.append(make_event(universe_id, session_id="seance-1", actor="centre"))
    log.append(make_event(universe_id, session_id="seance-2", actor="centre"))
    log.append(
        make_event(
            universe_id,
            session_id="seance-2",
            actor="droite",
            event_type=EventType.VOTE,
            content={"position": "pour"},
        )
    )
    assert len(log.read(universe_id, session_id="seance-2")) == 2
    assert len(log.read(universe_id, actor="centre")) == 2
    [vote] = log.read(universe_id, event_type=EventType.VOTE)
    assert vote.event_type == EventType.VOTE
    assert vote.content == {"position": "pour"}


def test_universes_are_isolated(log, universe_id):
    other = f"{universe_id}-autre"
    log.append(make_event(universe_id))
    log.append(make_event(other))
    assert {e.universe_id for e in log.read(universe_id)} == {universe_id}


def test_recipient_is_optional(log, universe_id):
    public = log.append(make_event(universe_id))
    private = log.append(make_event(universe_id, recipient="centre"))
    assert public.recipient is None
    assert private.recipient == "centre"


def test_log_is_append_only():
    public_methods = {name for name in dir(EventLog) if not name.startswith("_")}
    assert public_methods == {"append", "read"}
