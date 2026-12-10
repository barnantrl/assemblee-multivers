"""Sous-graphe agent avec le faux modèle : validation, réessai, abandon, journal."""

import random
from pathlib import Path

import pytest
from conftest import InMemoryEventLog
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from assemblee.actions.tools import SpeakAction, VoteAction
from assemblee.config import Settings
from assemblee.events.log import EventType
from assemblee.graph.agent import SessionView, build_agent_graph
from assemblee.graph.deps import SessionDeps
from assemblee.llm import LLMCallLimitReached, UsageTracker, make_chat_model
from assemblee.rules import SPEECH_MAX_CHARS, Phase
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"
ORDER = ["droite", "gauche", "centre", "extreme_droite", "extreme_gauche"]


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


def tool_reply(name: str, call_id: str = "appel1", **args) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def session_view(**overrides) -> SessionView:
    view = SessionView(
        universe_id="univers-test",
        session_id="seance-1",
        law_id="abolition_peine_de_mort",
        speaking_order=ORDER,
        spoken=[],
        speeches=[],
        votes={},
    )
    return {**view, **overrides}


def run_agent(world, replies, phase, agent_id="droite", callbacks=None, **session):
    settings = Settings(_env_file=None, llm_provider="fake")
    model = make_chat_model(settings, fake_responses=replies, callbacks=callbacks)
    log = InMemoryEventLog()
    graph = build_agent_graph(
        SessionDeps(world=world, rng=random.Random(0), model=model, event_log=log)
    )
    state = graph.invoke(
        {"agent_id": agent_id, "phase": phase, "session": session_view(**session)}
    )
    return state, log


def types(log: InMemoryEventLog) -> list[EventType]:
    return [e.event_type for e in log.events]


def test_valid_speech_first_try(world):
    state, log = run_agent(
        world,
        [tool_reply("parler_en_seance", texte="Nous voterons contre.")],
        Phase.DEBATE,
    )
    assert state["attempts"] == 1
    assert state["action"] == SpeakAction(texte="Nous voterons contre.")
    assert state["refusals"] == []
    assert types(log) == [EventType.SPEECH]
    event = log.events[0]
    assert event.actor == "droite"
    assert event.phase == Phase.DEBATE
    assert event.universe_id == "univers-test"
    assert event.session_id == "seance-1"
    assert event.content == {"text": "Nous voterons contre."}


def test_context_contains_prompts(world):
    state, _ = run_agent(
        world, [tool_reply("parler_en_seance", texte="Bonjour.")], Phase.DEBATE
    )
    system, instruction = state["messages"][0], state["messages"][1]
    assert world.group("droite").name in system.content
    assert world.law("abolition_peine_de_mort").title in system.content
    assert "Débat public" in instruction.content


def test_retry_after_missing_tool_call(world):
    state, log = run_agent(
        world,
        [
            AIMessage(content="Je réfléchis."),
            tool_reply("parler_en_seance", texte="Contre."),
        ],
        Phase.DEBATE,
    )
    assert state["attempts"] == 2
    assert state["action"] == SpeakAction(texte="Contre.")
    assert types(log) == [EventType.ACTION_REFUSED, EventType.SPEECH]
    # Sans appel d'outil, la raison revient comme message utilisateur.
    refusal = state["messages"][3]
    assert isinstance(refusal, HumanMessage)
    assert "parler_en_seance" in refusal.content


def test_refusal_reason_sent_back_as_tool_message(world):
    state, log = run_agent(
        world,
        [
            tool_reply("voter", position="pour", explication="?"),
            tool_reply("parler_en_seance", texte="Contre."),
        ],
        Phase.DEBATE,
    )
    refusal = state["messages"][3]
    assert isinstance(refusal, ToolMessage)
    assert refusal.tool_call_id == "appel1"
    assert "voter n'est pas disponible" in refusal.content
    assert log.events[0].content == {"reason": state["refusals"][0], "attempt": 1}


def test_gives_up_after_three_refusals(world):
    state, log = run_agent(
        world,
        [
            AIMessage(content="Rien."),
            tool_reply("parler_en_seance", texte="x" * (SPEECH_MAX_CHARS + 1)),
            tool_reply("voter", position="pour", explication="?"),
            tool_reply("parler_en_seance", texte="Jamais appelé."),
        ],
        Phase.DEBATE,
    )
    assert state["attempts"] == 3
    assert state["action"] is None
    assert len(state["refusals"]) == 3
    assert "dépasse" in state["refusals"][1]
    assert types(log) == [EventType.ACTION_REFUSED] * 3


def test_rules_refuse_speaking_out_of_turn(world):
    # La gauche n'est pas la première dans l'ordre de parole.
    state, log = run_agent(
        world,
        [tool_reply("parler_en_seance", texte="Contre.")] * 3,
        Phase.DEBATE,
        agent_id="gauche",
    )
    assert state["action"] is None
    assert "pas votre tour" in state["refusals"][0]
    assert EventType.SPEECH not in types(log)


def test_valid_vote(world):
    state, log = run_agent(
        world,
        [tool_reply("voter", position="contre", explication="Ligne rouge.")],
        Phase.FINAL_VOTE,
        spoken=ORDER,
    )
    assert state["action"] == VoteAction(position="contre", explication="Ligne rouge.")
    assert types(log) == [EventType.VOTE]
    assert log.events[0].content == {
        "position": "contre",
        "explanation": "Ligne rouge.",
    }


def test_invalid_vote_position_then_valid(world):
    state, log = run_agent(
        world,
        [
            tool_reply("voter", position="peut-être", explication="?"),
            tool_reply("voter", position="abstention", explication="Prudence."),
        ],
        Phase.FINAL_VOTE,
    )
    assert "« position » invalide" in state["refusals"][0]
    assert state["action"].position == "abstention"
    assert types(log) == [EventType.ACTION_REFUSED, EventType.VOTE]


def test_cannot_vote_twice(world):
    state, log = run_agent(
        world,
        [tool_reply("voter", position="pour", explication="Encore.")] * 3,
        Phase.FINAL_VOTE,
        votes={"droite": "contre"},
    )
    assert state["action"] is None
    assert "déjà voté" in state["refusals"][0]
    assert EventType.VOTE not in types(log)


def test_call_limit_propagates(world):
    tracker = UsageTracker("univers-test", "faux", max_calls=1)
    with pytest.raises(LLMCallLimitReached):
        run_agent(
            world,
            [AIMessage(content="Rien."), tool_reply("parler_en_seance", texte="x")],
            Phase.DEBATE,
            callbacks=[tracker],
        )
