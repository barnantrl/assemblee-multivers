"""Schéma de la table du journal d'événements (SQLAlchemy Core)."""

from sqlalchemy import (
    BigInteger,
    Column,
    Engine,
    Identity,
    Index,
    MetaData,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP

metadata = MetaData()

# Table en ajout seul : on n'y fait jamais d'UPDATE ni de DELETE.
events = Table(
    "events",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    # clock_timestamp() : heure réelle de l'insertion, même dans une transaction.
    Column(
        "created_at",
        TIMESTAMP(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    ),
    Column("universe_id", Text, nullable=False),
    Column("session_id", Text, nullable=False),
    Column("phase", Text, nullable=False),
    Column("event_type", Text, nullable=False),
    Column("actor", Text, nullable=False),
    # Destinataire d'un message privé ; NULL = public.
    Column("recipient", Text, nullable=True),
    Column("content", JSONB, nullable=False),
    Index("ix_events_universe_session", "universe_id", "session_id", "id"),
)


def init_schema(engine: Engine) -> None:
    """Crée la table si elle n'existe pas encore."""
    metadata.create_all(engine)
