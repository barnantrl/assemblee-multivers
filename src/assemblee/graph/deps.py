"""Dépendances passées aux nœuds des graphes (par fermeture, sans état global)."""

import random
from dataclasses import dataclass
from typing import Protocol

from langchain_core.language_models import BaseChatModel

from assemblee.events.log import Event, NewEvent
from assemblee.world.models import World


class EventSink(Protocol):
    """Ce dont les graphes ont besoin du journal : écrire un événement."""

    def append(self, event: NewEvent) -> Event: ...


@dataclass(frozen=True)
class SessionDeps:
    world: World
    # Seule source d'aléatoire de l'univers (graine de la configuration).
    rng: random.Random
    model: BaseChatModel
    event_log: EventSink
