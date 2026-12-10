"""Assemblage d'une séance : configuration, modèle, compteur de coût, graphe."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage

from assemblee.config import Settings
from assemblee.events.log import EventType, NewEvent
from assemblee.graph.deps import EventSink, SessionDeps
from assemblee.graph.session import build_session_graph
from assemblee.graph.state import SessionState, initial_state
from assemblee.llm import UsageTracker, make_chat_model
from assemblee.rules import Phase
from assemblee.world import World


@dataclass
class SessionRun:
    """Une séance en cours ou terminée : identifiant, compteur de coût, état final."""

    session_id: str
    tracker: UsageTracker
    state: SessionState | None = None


def new_session_id(law_id: str) -> str:
    """Identifiant unique par lancement : relancer une loi n'écrase rien."""
    return f"{law_id}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"


def generic_fake_responses(n_groups: int) -> list[AIMessage]:
    """Réponses du mode fake : une intervention générique puis une abstention par groupe."""

    def call(name: str, args: dict[str, Any], i: int) -> AIMessage:
        return AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": f"fake{i}"}]
        )

    speeches = [
        call("parler_en_seance", {"texte": "Intervention de test (mode fake)."}, i)
        for i in range(n_groups)
    ]
    votes = [
        call("voter", {"position": "abstention", "explication": "Mode fake."}, i)
        for i in range(n_groups)
    ]
    return speeches + votes


def run_session(
    settings: Settings,
    world: World,
    law_id: str,
    event_log: EventSink,
    run: SessionRun | None = None,
    *,
    fake_responses: Iterable[AIMessage | str] | None = None,
) -> SessionRun:
    """Joue une séance sur une loi.

    `run` peut être créé à l'avance (`start_run`) pour garder le compteur de coût
    si la séance s'arrête en route (plafond d'appels atteint).
    """
    run = run or start_run(settings, law_id)
    if settings.llm_provider == "fake" and fake_responses is None:
        fake_responses = generic_fake_responses(len(world.groups))
    model = make_chat_model(
        settings, fake_responses=fake_responses, callbacks=[run.tracker]
    )
    deps = SessionDeps(
        world=world,
        rng=random.Random(settings.seed),
        model=model,
        event_log=event_log,
    )
    graph = build_session_graph(deps)
    try:
        run.state = graph.invoke(
            initial_state(settings.universe_id, run.session_id, law_id)
        )
    finally:
        # Le coût est écrit même si la séance s'arrête en route (plafond atteint).
        event_log.append(
            NewEvent(
                universe_id=settings.universe_id,
                session_id=run.session_id,
                phase=Phase.RESULT if run.state else "interrupted",
                event_type=EventType.SESSION_COST,
                actor="engine",
                content=run.tracker.usage(),
            )
        )
    return run


def start_run(settings: Settings, law_id: str) -> SessionRun:
    return SessionRun(
        session_id=new_session_id(law_id),
        tracker=UsageTracker(
            settings.universe_id,
            # Le faux modèle n'a pas de prix : coût affiché « inconnu ».
            settings.llm_model if settings.llm_provider == "mistral" else "fake",
            settings.max_llm_calls,
        ),
    )
