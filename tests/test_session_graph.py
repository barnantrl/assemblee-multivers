"""Graphe de séance avec le faux modèle : parcours complet, échecs, plafond, reproductibilité."""

import random
from pathlib import Path

import pytest
from conftest import InMemoryEventLog
from langchain_core.messages import AIMessage

from assemblee.config import Settings
from assemblee.events.log import EventType
from assemblee.graph.deps import SessionDeps
from assemblee.graph.session import build_session_graph
from assemblee.graph.state import initial_state
from assemblee.llm import LLMCallLimitReached, UsageTracker, make_chat_model
from assemblee.rules import Phase, make_speaking_order
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"
SEED = 42
LAW = "abolition_peine_de_mort"
# Scénario « peine de mort » : G+EG pour (35), D+ED contre (38), Centre abstention.
VOTES = {
    "gauche": "pour",
    "extreme_gauche": "pour",
    "droite": "contre",
    "extreme_droite": "contre",
    "centre": "abstention",
}
NOTHING = AIMessage(content="Je n'agis pas.")


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


@pytest.fixture(scope="module")
def order(world) -> list[str]:
    # Même graine que la séance : on connaît l'ordre de parole à l'avance.
    return make_speaking_order(world, random.Random(SEED))


def speech(group: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "parler_en_seance",
                "args": {"texte": f"Discours {group}."},
                "id": "a1",
            }
        ],
    )


def vote(position: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "voter",
                "args": {"position": position, "explication": "Cohérence."},
                "id": "a1",
            }
        ],
    )


def run_session(world, replies, max_calls=200):
    settings = Settings(_env_file=None, llm_provider="fake")
    tracker = UsageTracker("univers-test", "faux", max_calls=max_calls)
    model = make_chat_model(settings, fake_responses=replies, callbacks=[tracker])
    log = InMemoryEventLog()
    deps = SessionDeps(world=world, rng=random.Random(SEED), model=model, event_log=log)
    graph = build_session_graph(deps)
    state = graph.invoke(initial_state("univers-test", "seance-1", LAW))
    return state, log, tracker


def full_script(order):
    return [speech(g) for g in order] + [vote(VOTES[g]) for g in order]


def test_full_session(world, order):
    state, log, tracker = run_session(world, full_script(order))

    assert state["phase"] == Phase.RESULT
    assert state["speaking_order"] == order
    assert [s["group"] for s in state["speeches"]] == order
    assert state["votes"] == VOTES
    result = state["result"]
    assert (result.for_, result.against, result.abstain) == (35, 38, 27)
    assert result.adopted is False
    assert tracker.calls == 10

    types = [e.event_type for e in log.events]
    assert types == (
        [EventType.LAW_TABLED, EventType.SPEAKING_ORDER]
        + [EventType.SPEECH] * 5
        + [EventType.VOTE] * 5
        + [EventType.VOTE_RESULT]
    )
    assert all(e.universe_id == "univers-test" for e in log.events)
    assert all(e.session_id == "seance-1" for e in log.events)
    assert [e.phase for e in log.events] == (
        [Phase.TABLING] * 2
        + [Phase.DEBATE] * 5
        + [Phase.FINAL_VOTE] * 5
        + [Phase.RESULT]
    )
    assert log.events[0].actor == "gouvernement"
    assert log.events[1].content == {"order": order}
    assert [e.actor for e in log.events[2:7]] == order
    assert log.events[-1].content["adopted"] is False


def test_failed_speaker_is_skipped(world, order):
    failing = order[1]
    replies = [speech(order[0]), NOTHING, NOTHING, NOTHING]
    replies += [speech(g) for g in order[2:]] + [vote(VOTES[g]) for g in order]
    state, log, _ = run_session(world, replies)

    assert state["spoken"] == order
    assert failing not in [s["group"] for s in state["speeches"]]
    assert len(state["speeches"]) == 4
    refused = [e for e in log.events if e.event_type == EventType.ACTION_REFUSED]
    assert [e.actor for e in refused] == [failing] * 3
    assert state["result"] is not None


def test_failed_voter_counts_as_not_voting(world, order):
    failing = "centre"
    replies = [speech(g) for g in order]
    for g in order:
        replies += [NOTHING] * 3 if g == failing else [vote(VOTES[g])]
    state, _, _ = run_session(world, replies)

    assert failing not in state["votes"]
    assert state["voters"] == order
    result = state["result"]
    assert result.not_voting == world.group(failing).seats
    assert result.by_group[failing] is None
    assert result.adopted is False


def test_call_limit_stops_session(world, order):
    with pytest.raises(LLMCallLimitReached):
        run_session(world, full_script(order), max_calls=3)


def test_same_seed_same_session(world, order):
    _, first, _ = run_session(world, full_script(order))
    _, second, _ = run_session(world, full_script(order))

    def trace(log):
        return [(e.event_type, e.actor, e.phase, e.content) for e in log.events]

    assert trace(first) == trace(second)
