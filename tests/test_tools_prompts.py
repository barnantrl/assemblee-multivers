"""Tests des outils des agents et des prompts."""

from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from assemblee.actions import (
    TOOLS_BY_PHASE,
    SpeakAction,
    VoteAction,
    parse_tool_calls,
)
from assemblee.agents import law_prompt, phase_prompt, system_prompt
from assemblee.rules import Phase
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


def call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": "appel-1", "type": "tool_call"}


# --- Outils ---


def test_tool_names_seen_by_model_are_french():
    names = {
        convert_to_openai_tool(schema)["function"]["name"]
        for schema in TOOLS_BY_PHASE.values()
    }
    assert names == {"parler_en_seance", "voter"}


def test_parse_valid_speech():
    parsed = parse_tool_calls(
        [call("parler_en_seance", texte="Chers collègues")], Phase.DEBATE
    )
    assert parsed.refusal is None
    assert parsed.action == SpeakAction(texte="Chers collègues")
    assert parsed.tool_call_id == "appel-1"


def test_parse_valid_vote():
    parsed = parse_tool_calls(
        [call("voter", position="contre", explication="Ligne rouge.")], Phase.FINAL_VOTE
    )
    assert parsed.action == VoteAction(position="contre", explication="Ligne rouge.")


@pytest.mark.parametrize(
    ("tool_calls", "phase", "expected"),
    [
        ([], Phase.DEBATE, "parler_en_seance"),  # pas d'appel d'outil
        (
            [call("voter", position="pour", explication="x")],
            Phase.DEBATE,
            "pas disponible",
        ),
        ([call("parler_en_seance")], Phase.DEBATE, "« texte » manquant"),
        (
            [call("voter", position="peut-être", explication="x")],
            Phase.FINAL_VOTE,
            "« position » invalide",
        ),
        (
            [call("parler_en_seance", texte="a"), call("parler_en_seance", texte="b")],
            Phase.DEBATE,
            "Une seule action",
        ),
        ([call("parler_en_seance", texte="a")], Phase.RESULT, "Aucune action"),
    ],
)
def test_parse_refusals(tool_calls, phase, expected):
    parsed = parse_tool_calls(tool_calls, phase)
    assert parsed.action is None
    assert expected in parsed.refusal


# --- Prompts ---


def test_system_prompt_contains_only_own_secrets(world):
    prompt = system_prompt(world, "droite")
    for goal in world.group("droite").private.secret_goals:
        assert goal in prompt
    for goal in world.group("gauche").private.secret_goals:
        assert goal not in prompt
    # La règle d'adoption vient de l'article 1, sans doublon.
    assert "plus de voix pour que de voix contre" in prompt
    assert world.universe.assembly.adoption_rule not in prompt


def test_system_prompt_contains_own_relations_only(world):
    prompt = system_prompt(world, "droite")
    for rel in world.relations_from("droite"):
        assert rel.memory in prompt
    for rel in world.relations_from("centre"):
        assert rel.memory not in prompt


def test_law_prompt_hides_orientation(world):
    law = world.law("abolition_peine_de_mort")
    prompt = law_prompt(law)
    assert law.title in prompt
    assert all(article in prompt for article in law.articles)
    assert "orientation" not in prompt.lower()
    assert "-4" not in prompt


def test_debate_prompt_lists_previous_speeches(world):
    speeches = [{"group": "centre", "text": "Nous soutenons ce texte."}]
    prompt = phase_prompt(world, "gauche", Phase.DEBATE, ["centre", "gauche"], speeches)
    assert "Renouveau Républicain : Nous soutenons ce texte." in prompt
    assert "parler_en_seance" in prompt


def test_vote_prompt_has_no_votes(world):
    speeches = [{"group": "centre", "text": "Nous soutenons ce texte."}]
    prompt = phase_prompt(world, "gauche", Phase.FINAL_VOTE, ["centre"], speeches)
    assert "voter" in prompt
    for word in ("a voté", "pour :", "contre :"):
        assert word not in prompt
