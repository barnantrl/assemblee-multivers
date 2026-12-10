"""Sous-graphe agent : contexte, appel du modèle, validation, réessai, application.

La boucle est écrite explicitement : le moteur valide chaque action avec les règles
de rules/, et une action refusée n'a pas lieu.
"""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph

from assemblee.actions.tools import (
    TOOLS_BY_PHASE,
    Action,
    SpeakAction,
    VoteAction,
    parse_tool_calls,
)
from assemblee.agents.prompts import law_prompt, phase_prompt, system_prompt
from assemblee.events.log import EventType, NewEvent
from assemblee.graph.deps import SessionDeps
from assemblee.rules import Phase, can_speak, can_vote

# 1 essai + 2 réessais au plus.
MAX_ATTEMPTS = 3


class SessionView(TypedDict):
    """Ce que l'agent reçoit de la séance (lecture seule)."""

    universe_id: str
    session_id: str
    law_id: str
    speaking_order: list[str]
    spoken: list[str]
    speeches: list[dict[str, str]]
    # Sert seulement à la validation (déjà voté ?), jamais montré au modèle.
    votes: dict[str, str]


class AgentState(TypedDict):
    agent_id: str
    phase: Phase
    session: SessionView
    # add_messages ajoute les nouveaux messages au lieu de remplacer la liste.
    messages: Annotated[list[AnyMessage], add_messages]
    attempts: int
    action: Action | None
    refusals: list[str]


def _event(state: AgentState, event_type: EventType, content: dict[str, Any]):
    session = state["session"]
    return NewEvent(
        universe_id=session["universe_id"],
        session_id=session["session_id"],
        phase=state["phase"],
        event_type=event_type,
        actor=state["agent_id"],
        content=content,
    )


def _refusal_messages(response: AnyMessage, reason: str) -> list[AnyMessage]:
    """Renvoie la raison du refus au modèle, sous la forme qu'attend l'API."""
    tool_calls = response.tool_calls if isinstance(response, AIMessage) else []
    if not tool_calls:
        return [HumanMessage(f"Action refusée : {reason}")]
    # Chaque appel d'outil doit recevoir une réponse.
    return [
        ToolMessage(
            f"Action refusée : {reason}", tool_call_id=call["id"], status="error"
        )
        for call in tool_calls
    ]


def build_agent_graph(deps: SessionDeps) -> CompiledStateGraph:
    """Construit le sous-graphe d'un agent ; les dépendances sont capturées par fermeture."""
    world = deps.world

    def build_context(state: AgentState) -> dict[str, Any]:
        session = state["session"]
        group_id = state["agent_id"]
        law = world.law(session["law_id"])
        system = f"{system_prompt(world, group_id)}\n\n{law_prompt(law)}"
        instruction = phase_prompt(
            world,
            group_id,
            state["phase"],
            session["speaking_order"],
            session["speeches"],
        )
        return {
            "messages": [SystemMessage(system), HumanMessage(instruction)],
            "attempts": 0,
            "action": None,
            "refusals": [],
        }

    def call_model(state: AgentState) -> dict[str, Any]:
        # tool_choice="any" : le modèle doit appeler un outil.
        model = deps.model.bind_tools(
            [TOOLS_BY_PHASE[state["phase"]]], tool_choice="any"
        )
        response = model.invoke(state["messages"])
        return {"messages": [response], "attempts": state["attempts"] + 1}

    def validate(state: AgentState) -> dict[str, Any]:
        response = state["messages"][-1]
        tool_calls = response.tool_calls if isinstance(response, AIMessage) else []
        parsed = parse_tool_calls(tool_calls, state["phase"])
        reason = parsed.refusal
        if parsed.action is not None:
            reason = _check_rules(state, parsed.action)
        if reason is None:
            return {"action": parsed.action}

        deps.event_log.append(
            _event(
                state,
                EventType.ACTION_REFUSED,
                {"reason": reason, "attempt": state["attempts"]},
            )
        )
        return {
            "messages": _refusal_messages(response, reason),
            "refusals": [*state["refusals"], reason],
        }

    def _check_rules(state: AgentState, action: Action) -> str | None:
        """Règles du jeu (Python pur) ; renvoie la raison du refus ou None."""
        session = state["session"]
        if isinstance(action, SpeakAction):
            decision = can_speak(
                state["agent_id"],
                state["phase"],
                session["speaking_order"],
                session["spoken"],
                action.texte,
            )
        else:
            decision = can_vote(
                state["agent_id"],
                state["phase"],
                world,
                session["votes"],
                action.position,
            )
        return None if decision.allowed else decision.reason

    def route_after_validate(state: AgentState) -> str:
        if state["action"] is not None:
            return "apply"
        if state["attempts"] < MAX_ATTEMPTS:
            return "call_model"
        return "give_up"

    def apply(state: AgentState) -> dict[str, Any]:
        action = state["action"]
        if isinstance(action, VoteAction):
            event_type = EventType.VOTE
            content = {"position": action.position, "explanation": action.explication}
        else:
            event_type = EventType.SPEECH
            content = {"text": action.texte}
        deps.event_log.append(_event(state, event_type, content))
        return {}

    def give_up(state: AgentState) -> dict[str, Any]:
        # Trois refus : l'action n'a pas lieu.
        return {"action": None}

    graph = StateGraph(AgentState)
    graph.add_node("build_context", build_context)
    graph.add_node("call_model", call_model)
    graph.add_node("validate", validate)
    graph.add_node("apply", apply)
    graph.add_node("give_up", give_up)
    graph.add_edge(START, "build_context")
    graph.add_edge("build_context", "call_model")
    graph.add_edge("call_model", "validate")
    graph.add_conditional_edges(
        "validate", route_after_validate, ["apply", "call_model", "give_up"]
    )
    graph.add_edge("apply", END)
    graph.add_edge("give_up", END)
    return graph.compile(name="agent")
