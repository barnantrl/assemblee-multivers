"""Graphe de séance : dépôt → débat (1 tour) → vote final → résultat.

Chaque groupe agit par le sous-graphe agent, appelé depuis un nœud.
"""

from dataclasses import asdict
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from assemblee.events.log import EventType, NewEvent
from assemblee.graph.agent import SessionView, build_agent_graph
from assemblee.graph.deps import SessionDeps
from assemblee.graph.state import SessionState
from assemblee.rules import Phase, make_speaking_order, next_speaker, tally

GOVERNMENT = "gouvernement"
PRESIDENT = "president_seance"


def build_session_graph(deps: SessionDeps) -> CompiledStateGraph:
    """Construit le graphe d'une séance ; les dépendances sont capturées par fermeture."""
    world = deps.world
    agent_graph = build_agent_graph(deps)

    def log(
        state: SessionState,
        phase: Phase,
        event_type: EventType,
        actor: str,
        content: dict[str, Any],
    ) -> None:
        deps.event_log.append(
            NewEvent(
                universe_id=state["universe_id"],
                session_id=state["session_id"],
                phase=phase,
                event_type=event_type,
                actor=actor,
                content=content,
            )
        )

    def run_agent(state: SessionState, agent_id: str, phase: Phase, votes) -> Any:
        """Appelle le sous-graphe agent et renvoie l'action validée (ou None)."""
        view = SessionView(
            universe_id=state["universe_id"],
            session_id=state["session_id"],
            law_id=state["law_id"],
            speaking_order=state["speaking_order"],
            spoken=state["spoken"],
            speeches=state["speeches"],
            votes=votes,
        )
        final = agent_graph.invoke(
            {"agent_id": agent_id, "phase": phase, "session": view}
        )
        return final["action"]

    def tabling(state: SessionState) -> dict[str, Any]:
        # Semaine 1 : dépôt et ordre de parole sont des actions du moteur, sans LLM.
        law = world.law(state["law_id"])
        log(
            state,
            Phase.TABLING,
            EventType.LAW_TABLED,
            GOVERNMENT,
            {"law_id": law.id, "title": law.title, "articles": law.articles},
        )
        order = make_speaking_order(world, deps.rng)
        log(state, Phase.TABLING, EventType.SPEAKING_ORDER, PRESIDENT, {"order": order})
        return {"phase": Phase.DEBATE, "speaking_order": order}

    def debate_turn(state: SessionState) -> dict[str, Any]:
        speaker = next_speaker(state["speaking_order"], state["spoken"])
        action = run_agent(state, speaker, Phase.DEBATE, votes={})
        update: dict[str, Any] = {"spoken": [*state["spoken"], speaker]}
        if action is not None:
            update["speeches"] = [
                *state["speeches"],
                {"group": speaker, "text": action.texte},
            ]
        return update

    def vote_turn(state: SessionState) -> dict[str, Any]:
        voter = next_speaker(state["speaking_order"], state["voters"])
        # Vote secret : l'agent ne reçoit aucun vote des autres groupes.
        action = run_agent(state, voter, Phase.FINAL_VOTE, votes={})
        update: dict[str, Any] = {
            "phase": Phase.FINAL_VOTE,
            "voters": [*state["voters"], voter],
        }
        if action is not None:
            update["votes"] = {**state["votes"], voter: action.position}
        return update

    def result(state: SessionState) -> dict[str, Any]:
        outcome = tally(world, state["votes"])
        log(state, Phase.RESULT, EventType.VOTE_RESULT, PRESIDENT, asdict(outcome))
        return {"phase": Phase.RESULT, "result": outcome}

    def after_debate(state: SessionState) -> str:
        if next_speaker(state["speaking_order"], state["spoken"]) is None:
            return "vote_turn"
        return "debate_turn"

    def after_vote(state: SessionState) -> str:
        if next_speaker(state["speaking_order"], state["voters"]) is None:
            return "result"
        return "vote_turn"

    graph = StateGraph(SessionState)
    graph.add_node("tabling", tabling)
    graph.add_node("debate_turn", debate_turn)
    graph.add_node("vote_turn", vote_turn)
    graph.add_node("result", result)
    graph.add_edge(START, "tabling")
    graph.add_edge("tabling", "debate_turn")
    graph.add_conditional_edges(
        "debate_turn", after_debate, ["debate_turn", "vote_turn"]
    )
    graph.add_conditional_edges("vote_turn", after_vote, ["vote_turn", "result"])
    graph.add_edge("result", END)
    return graph.compile(name="session")
