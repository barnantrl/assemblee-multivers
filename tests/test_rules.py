"""Tests des règles du jeu, sur le vrai monde."""

import random
from pathlib import Path

import pytest

from assemblee.rules import (
    SPEECH_MAX_CHARS,
    Phase,
    can_speak,
    can_vote,
    make_speaking_order,
    next_speaker,
    tally,
)
from assemblee.world import World, load_world

WORLD_DIR = Path(__file__).resolve().parents[1] / "monde"
ORDER = ["gauche", "centre", "droite", "extreme_droite", "extreme_gauche"]


@pytest.fixture(scope="module")
def world() -> World:
    return load_world(WORLD_DIR)


# --- Ordre de parole ---


def test_speaking_order_is_permutation_of_groups(world):
    order = make_speaking_order(world, random.Random(1))
    assert sorted(order) == sorted(group.id for group in world.groups)


def test_speaking_order_is_reproducible(world):
    assert make_speaking_order(world, random.Random(7)) == make_speaking_order(
        world, random.Random(7)
    )
    orders = {tuple(make_speaking_order(world, random.Random(s))) for s in range(5)}
    assert len(orders) > 1


def test_next_speaker():
    assert next_speaker(ORDER, set()) == "gauche"
    assert next_speaker(ORDER, {"gauche", "centre"}) == "droite"
    assert next_speaker(ORDER, set(ORDER)) is None


# --- Prise de parole ---


def test_can_speak_on_turn():
    assert can_speak(
        "gauche", Phase.DEBATE, ORDER, set(), "Mes chers collègues…"
    ).allowed


@pytest.mark.parametrize(
    ("agent_id", "phase", "spoken", "text"),
    [
        ("gauche", Phase.FINAL_VOTE, set(), "Bonjour"),  # mauvaise phase
        ("journaliste", Phase.DEBATE, set(), "Bonjour"),  # acteur
        ("centre", Phase.DEBATE, set(), "Bonjour"),  # pas son tour
        ("gauche", Phase.DEBATE, {"gauche"}, "Encore"),  # deuxième intervention
        ("gauche", Phase.DEBATE, set(), "   "),  # texte vide
        ("gauche", Phase.DEBATE, set(), "x" * (SPEECH_MAX_CHARS + 1)),  # trop long
    ],
)
def test_can_speak_refusals(agent_id, phase, spoken, text):
    decision = can_speak(agent_id, phase, ORDER, spoken, text)
    assert not decision.allowed
    assert decision.reason


# --- Validité d'un vote ---


def test_can_vote_valid(world):
    assert can_vote("centre", Phase.FINAL_VOTE, world, {}, "pour").allowed


@pytest.mark.parametrize(
    ("agent_id", "phase", "votes", "position"),
    [
        ("centre", Phase.DEBATE, {}, "pour"),  # vote pas ouvert
        ("gouvernement", Phase.FINAL_VOTE, {}, "pour"),  # acteur
        ("centre", Phase.FINAL_VOTE, {"centre": "pour"}, "contre"),  # double vote
        ("centre", Phase.FINAL_VOTE, {}, "peut-être"),  # position invalide
    ],
)
def test_can_vote_refusals(world, agent_id, phase, votes, position):
    decision = can_vote(agent_id, phase, world, votes, position)
    assert not decision.allowed
    assert decision.reason


# --- Décompte pondéré ---


def votes_for(supporters: list[str], others: str = "contre") -> dict[str, str]:
    return {g: ("pour" if g in supporters else others) for g in ORDER}


def test_three_group_majority_adopts(world):
    result = tally(world, votes_for(["centre", "droite", "extreme_droite"]))
    assert result.for_ == 65
    assert result.against == 35
    assert result.adopted


def test_no_pair_adopts(world):
    result = tally(world, votes_for(["centre", "gauche"]))
    assert result.for_ == 50
    assert not result.adopted


def test_close_three_group_votes(world):
    assert not tally(
        world, votes_for(["extreme_droite", "droite", "extreme_gauche"])
    ).adopted
    assert tally(world, votes_for(["gauche", "droite", "extreme_gauche"])).for_ == 52


def test_exactly_majority_adopts(world):
    # Copie aux sièges modifiés (total toujours 100) pour atteindre 51 pile.
    groups = [
        g.model_copy(update={"seats": {"centre": 26, "droite": 18}.get(g.id, g.seats)})
        for g in world.groups
    ]
    modified = world.model_copy(update={"groups": groups})
    result = tally(modified, votes_for(["extreme_droite", "droite", "extreme_gauche"]))
    assert result.for_ == 51
    assert result.adopted


def test_abstentions_and_absents(world):
    result = tally(
        world, {"centre": "pour", "gauche": "abstention", "droite": "contre"}
    )
    assert (result.for_, result.abstain, result.against) == (27, 23, 17)
    assert result.not_voting == 33
    assert result.for_ + result.against + result.abstain + result.not_voting == 100
    assert result.by_group["extreme_gauche"] is None
    assert not result.adopted


def test_tally_rejects_actor_vote(world):
    with pytest.raises(ValueError):
        tally(world, {"gouvernement": "pour"})
